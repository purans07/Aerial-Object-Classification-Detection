"""CPU training, checkpointing, and held-out evaluation for the custom CNN."""
from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.data_preprocessing import CLASS_TO_INDEX, INDEX_TO_CLASS, make_dataloader, seed_everything
from src.model import CustomCNN, count_parameters
from src.utils import PROJECT_ROOT, load_yaml


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        if patience < 1:
            raise ValueError("patience must be positive")
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def update(self, value: float) -> bool:
        if value < self.best - self.min_delta:
            self.best, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def _load_config(path: Path) -> tuple[dict[str, Any], Path]:
    config = load_yaml(path)
    project_root = path.resolve().parent.parent
    dataset_value = Path(config["classification"]["dataset_root"])
    dataset_root = dataset_value if dataset_value.is_absolute() else (path.resolve().parent / dataset_value).resolve()
    return config, dataset_root


def _build_model(config: dict[str, Any]) -> CustomCNN:
    model_cfg = config.get("model", {})
    return CustomCNN(num_classes=int(model_cfg.get("num_classes", 2)),
                     channels=tuple(model_cfg.get("channels", (32, 64, 128, 256))),
                     block_dropout=float(model_cfg.get("block_dropout", 0.1)),
                     head_dropout=float(model_cfg.get("head_dropout", 0.35)))


def _epoch(model: nn.Module, loader, criterion: nn.Module, optimizer=None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, seen = 0.0, 0, 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch_index, (images, labels) in enumerate(loader, start=1):
            if training and (batch_index % 50 == 0 or batch_index == len(loader)):
                print(f"  batches {batch_index}/{len(loader)}", flush=True)
            images = images.to("cpu", dtype=torch.float32)
            labels = labels.to("cpu", dtype=torch.long)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            size = labels.size(0)
            loss_sum += float(loss.detach()) * size
            correct += int((logits.detach().argmax(dim=1) == labels).sum())
            seen += size
    if seen == 0:
        raise RuntimeError("Encountered an empty data loader")
    return loss_sum / seen, correct / seen


def _save_history(history: list[dict[str, Any]], output_dir: Path) -> None:
    _atomic_json(output_dir / "training_history.json", {"epochs": history})

def _plot_history(history: list[dict[str, Any]], output_dir: Path) -> None:
    if not history:
        return
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Matplotlib is required to save training curves") from exc
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    for key, title, ylabel, filename in (
        ("accuracy", "Training and validation accuracy", "Accuracy", "custom_cnn_accuracy.png"),
        ("loss", "Training and validation loss", "Loss", "custom_cnn_loss.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, [row[f"train_{key}"] for row in history], marker="o", label="Train")
        ax.plot(epochs, [row[f"val_{key}"] for row in history], marker="o", label="Validation")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
        fig.savefig(figures_dir / filename, dpi=160); plt.close(fig)


def _save_report(history: list[dict[str, Any]], duration: float, model: nn.Module,
                 output_dir: Path, stopped_early: bool, interrupted: bool = False,
                 run_config: dict[str, Any] | None = None) -> None:
    if not history:
        return
    best = min(history, key=lambda row: row["val_loss"])
    best_accuracy = max(history, key=lambda row: row["val_accuracy"])
    run_config = run_config or {}
    lines = [
        "# Custom CNN Training Report", "", "## Configuration", "",
        "- Device: CPU", "- Optimizer: Adam", "- Loss: CrossEntropyLoss",
        f"- Input: 3×{run_config.get('image_size', 224)}×{run_config.get('image_size', 224)} RGB",
        "- Class mapping: Bird=0, Drone=1", f"- Batch size: {run_config.get('batch_size', 16)}",
        f"- Learning rate: {run_config.get('learning_rate', 0.001)}",
        f"- Maximum epochs: {run_config.get('max_epochs', 30)}",
        f"- Early stopping patience: {run_config.get('patience', 5)}", "",
        "## Results", "", f"- Epochs completed: {len(history)}",
        f"- Highest validation accuracy observed: {best_accuracy['val_accuracy']:.4f} ({best_accuracy['val_accuracy']*100:.2f}%) at epoch {best_accuracy['epoch']}",
        f"- Validation accuracy at lowest-loss checkpoint: {best['val_accuracy']:.4f} ({best['val_accuracy']*100:.2f}%)",
        f"- Best validation loss: {best['val_loss']:.6f}", f"- Training duration: {duration:.1f} seconds ({duration/60:.2f} minutes)",
        f"- Trainable parameters: {count_parameters(model):,}", f"- Stopped early: {stopped_early}",
        f"- Best checkpoint: `{output_dir / 'best_model.pth'}`", f"- Final checkpoint: `{output_dir / 'final_model.pth'}`", "",
        "The test set is evaluated after training from the best-validation checkpoint; its metrics are saved separately in `reports/custom_cnn_evaluation.json`.",
    ]
    (PROJECT_ROOT / "reports" / "custom_cnn_training_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def train(config_path: Path, max_epochs: int | None = None, batch_size: int | None = None,
          resume: bool = False) -> dict[str, Any]:
    config, dataset_root = _load_config(config_path)
    project_cfg = config.get("project", {})
    train_cfg = config.get("training", {})
    seed = int(project_cfg.get("seed", 42))
    seed_everything(seed)
    threads = int(train_cfg.get("num_threads", 4))
    torch.set_num_threads(max(1, threads))
    effective_batch = int(batch_size or train_cfg.get("batch_size", 16))
    epochs = int(max_epochs or train_cfg.get("epochs", 30))
    lr = float(train_cfg.get("learning_rate", 0.001))
    patience = int(train_cfg.get("early_stopping_patience", 5))
    image_size = int(config.get("classification", {}).get("image_size", 224))
    workers = int(config.get("classification", {}).get("num_workers", 0))
    output_dir = (config_path.resolve().parent / train_cfg.get("checkpoint_dir", "../models/custom_cnn")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_dir / "model_config.json", {
        "architecture": config.get("model", {}), "training": train_cfg,
        "class_to_index": CLASS_TO_INDEX, "index_to_class": INDEX_TO_CLASS,
        "image_size": image_size, "dataset_root": str(dataset_root), "device": "cpu", "seed": seed,
    })
    loaders = {
        split: make_dataloader(dataset_root, split, batch_size=effective_batch, image_size=image_size,
                               num_workers=workers, seed=seed)
        for split in ("train", "valid")
    }
    model = _build_model(config).to("cpu")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler_cfg = train_cfg.get("scheduler", {})
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=float(scheduler_cfg.get("factor", 0.5)),
        patience=int(scheduler_cfg.get("patience", 2)), min_lr=float(scheduler_cfg.get("min_lr", 1e-6)))
    stopper = EarlyStopping(patience=patience, min_delta=float(train_cfg.get("min_delta", 0.0)))
    history: list[dict[str, Any]] = []
    start_epoch, best_val_loss, best_epoch = 0, float("inf"), 0
    elapsed_before = 0.0
    latest = output_dir / "last_checkpoint.pth"
    if resume and latest.exists():
        saved = torch.load(latest, map_location="cpu")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        history = saved.get("history", [])
        start_epoch = int(saved["epoch"])
        best_val_loss = float(saved.get("best_val_loss", float("inf")))
        best_epoch = int(saved.get("best_epoch", 0))
        stopper.best = float(saved.get("early_stopping_best", best_val_loss))
        stopper.bad_epochs = int(saved.get("early_stopping_bad_epochs", 0))
        elapsed_before = float(saved.get("elapsed_training_seconds", sum(row.get("epoch_seconds", 0.0) for row in history)))
        print(f"Resuming from epoch {start_epoch + 1}", flush=True)
    started = time.monotonic()
    stopped_early = False
    interrupted_by_user = False
    try:
        for epoch_idx in range(start_epoch, epochs):
            epoch_start = time.monotonic()
            train_loss, train_accuracy = _epoch(model, loaders["train"], criterion, optimizer)
            val_loss, val_accuracy = _epoch(model, loaders["valid"], criterion)
            scheduler.step(val_loss)
            row = {"epoch": epoch_idx + 1, "train_loss": train_loss, "val_loss": val_loss,
                   "train_accuracy": train_accuracy, "val_accuracy": val_accuracy,
                   "learning_rate": optimizer.param_groups[0]["lr"],
                   "epoch_seconds": time.monotonic() - epoch_start}
            history.append(row)
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss, best_epoch = val_loss, epoch_idx + 1
                _atomic_torch_save(output_dir / "best_model.pth", {
                    "model_state_dict": model.state_dict(), "model_config": config.get("model", {}),
                    "epoch": epoch_idx + 1, "val_loss": val_loss, "val_accuracy": val_accuracy,
                    "class_to_index": CLASS_TO_INDEX,
                })
            should_stop = stopper.update(val_loss)
            _atomic_torch_save(output_dir / "last_checkpoint.pth", {
                "epoch": epoch_idx + 1, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                "history": history, "best_val_loss": best_val_loss, "best_epoch": best_epoch,
                "early_stopping_best": stopper.best, "early_stopping_bad_epochs": stopper.bad_epochs,
                "elapsed_training_seconds": elapsed_before + (time.monotonic() - started),
            })
            print(f"Epoch {epoch_idx+1:02d}/{epochs} | train loss {train_loss:.4f} acc {train_accuracy:.3%} | "
                  f"val loss {val_loss:.4f} acc {val_accuracy:.3%} | lr {row['learning_rate']:.2g} | "
                  f"{row['epoch_seconds']:.1f}s", flush=True)
            _save_history(history, output_dir)
            if should_stop:
                stopped_early = True
                print(f"Early stopping after epoch {epoch_idx+1} (patience {patience}).", flush=True)
                break
    except KeyboardInterrupt:
        interrupted_by_user = True
        # Drop any partial-epoch optimizer updates and restore the last complete epoch.
        if latest.exists():
            saved = torch.load(latest, map_location="cpu")
            model.load_state_dict(saved["model_state_dict"])
            history = saved.get("history", history)
            best_val_loss = float(saved.get("best_val_loss", best_val_loss))
            best_epoch = int(saved.get("best_epoch", best_epoch))
        print("Training interrupted; restored the last completed epoch from last_checkpoint.pth.", flush=True)
    duration = elapsed_before + (time.monotonic() - started)
    if interrupted_by_user and latest.exists():
        saved = torch.load(latest, map_location="cpu")
        saved["elapsed_training_seconds"] = duration
        _atomic_torch_save(latest, saved)
    if history:
        _atomic_torch_save(output_dir / "final_model.pth", {
            "model_state_dict": model.state_dict(), "model_config": config.get("model", {}),
            "epoch": history[-1]["epoch"], "class_to_index": CLASS_TO_INDEX,
        })
        _save_history(history, output_dir)
        _plot_history(history, output_dir)
        _save_report(history, duration, model, output_dir, stopped_early, interrupted_by_user,
                     {"image_size": image_size, "batch_size": effective_batch, "learning_rate": lr,
                      "max_epochs": epochs, "patience": patience})
    if not history:
        raise RuntimeError("Training did not complete an epoch; no final artifacts were created")
    return {"history": history, "duration_seconds": duration, "best_epoch": best_epoch,
            "best_val_loss": best_val_loss, "output_dir": str(output_dir),
            "interrupted": interrupted_by_user}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="resume from last_checkpoint.pth")
    args = parser.parse_args()
    result = train(args.config, args.epochs, args.batch_size, args.resume)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2), flush=True)
    if result["interrupted"]:
        sys.exit(130)
    from src.predict import evaluate_checkpoint
    evaluation = evaluate_checkpoint(result["output_dir"] + "/best_model.pth", args.config)
    print("Test evaluation:", json.dumps(evaluation, indent=2), flush=True)

if __name__ == "__main__":
    main()
