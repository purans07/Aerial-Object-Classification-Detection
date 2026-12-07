"""Train, evaluate, and export a CPU-oriented Ultralytics YOLO26n detector."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

from src.utils import PROJECT_ROOT
from src.yolo_pipeline import atomic_write_json, load_yolo_model, prediction_records, verify_dataset


def _load_settings(config_path: Path) -> tuple[dict, Path, Path]:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_config = (config_path.parent / settings["dataset_config"]).resolve()
    dataset_root = Path(yaml.safe_load(data_config.read_text(encoding="utf-8"))["path"]).resolve()
    weights = (config_path.parent / settings["model_weights"]).resolve()
    return settings, data_config, dataset_root


def _metric_value(values: dict, key: str):
    value = values.get(key)
    return float(value) if value is not None else None


def run(config_path: Path, resume: bool = False) -> dict:
    settings, data_config, dataset_root = _load_settings(config_path)
    verification = verify_dataset(dataset_root, data_config)
    root = PROJECT_ROOT / "models" / "yolo"
    run_name = settings.get("run_name", "detect_run")
    run_dir = root / run_name
    run_json = run_dir / "training_run.json"
    last = run_dir / "weights" / "last.pt"
    if resume:
        if not last.is_file():
            raise FileNotFoundError(f"No interrupted YOLO checkpoint to resume: {last}")
        model = load_yolo_model(last)
    else:
        if (run_dir / "weights" / "best.pt").exists() or last.exists():
            raise FileExistsError(f"Refusing to overwrite existing trained YOLO artifacts in {run_dir}; choose a new run_name or use --resume")
        weights = Path(settings["model_weights"])
        if not weights.is_absolute():
            weights = (config_path.parent / weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"Pretrained weights not found: {weights}")
        model = load_yolo_model(weights)

    prior = {}
    if resume and run_json.is_file():
        prior = json.loads(run_json.read_text(encoding="utf-8"))
    sessions = list(prior.get("training_sessions", []))
    session = {"started_unix": time.time(), "elapsed_seconds": 0.0, "status": "running"}
    sessions.append(session)
    run_dir.mkdir(parents=True, exist_ok=True)
    training_record = {
        "model": "YOLO26n",
        "pretrained_weights": str((config_path.parent / settings["model_weights"]).resolve()),
        "data_yaml": str(data_config),
        "dataset_verification": {
            "images": sum(v["images"] for v in verification["splits"].values()),
            "empty_labels": sum(v["empty_labels"] for v in verification["splits"].values()),
            "invalid_rows": len(verification["invalid_rows"]),
            "path_errors": verification["path_errors"],
        },
        "dataset_annotation_caveat": "81 empty labels were previously visually screened and likely contain unlabeled targets; metrics are provisional.",
        "settings": {k: settings[k] for k in ("imgsz", "batch", "epochs", "patience", "workers", "seed", "device", "save_period", "run_name")},
        "training_sessions": sessions,
    }
    atomic_write_json(run_json, training_record)
    start = time.monotonic()
    try:
        if resume:
            model.train(resume=True)
        else:
            model.train(
                data=str(data_config),
                imgsz=int(settings["imgsz"]),
                batch=int(settings["batch"]),
                epochs=int(settings["epochs"]),
                patience=int(settings["patience"]),
                workers=int(settings["workers"]),
                seed=int(settings["seed"]),
                deterministic=True,
                device=settings["device"],
                project=str(root),
                name=run_name,
                exist_ok=True,
                save=True,
                save_period=int(settings["save_period"]),
                pretrained=True,
                amp=False,
                plots=True,
                verbose=True,
                close_mosaic=5,
            )
    except KeyboardInterrupt:
        session["elapsed_seconds"] += time.monotonic() - start
        session["status"] = "interrupted"
        atomic_write_json(run_json, training_record)
        if last.is_file():
            message = f"Training interrupted; a completed-epoch checkpoint is saved at {last}. Resume with: python -m src.train_yolo --resume"
        else:
            message = "Training interrupted before the first epoch completed; no recovery checkpoint exists. Start a fresh run with: python -m src.train_yolo"
        print(message)
        return {"status": "interrupted", "last_checkpoint": str(last) if last.is_file() else None}
    session["elapsed_seconds"] += time.monotonic() - start
    session["status"] = "completed"
    training_record["training_duration_seconds"] = sum(s["elapsed_seconds"] for s in sessions)
    training_record["completed_epochs"] = _completed_epoch_count(run_dir)
    atomic_write_json(run_json, training_record)
    figure_dir = PROJECT_ROOT / "reports" / "figures" / "yolo"
    _plot_training_history(run_dir / "results.csv", figure_dir)

    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training completed without best checkpoint: {best}")
    best_model = load_yolo_model(best)
    evaluation_dir = PROJECT_ROOT / "reports" / "yolo" / "evaluation"
    metrics = best_model.val(
        data=str(data_config), split="test", imgsz=int(settings["imgsz"]),
        batch=int(settings["batch"]), workers=int(settings["workers"]),
        device=settings["device"], plots=True, project=str(evaluation_dir.parent),
        name=evaluation_dir.name, exist_ok=True, verbose=True,
    )
    result_dict = metrics.results_dict
    box_metrics = metrics.box
    per_class = {}
    for idx, class_id in enumerate(box_metrics.ap_class_index):
        p, r, ap50, ap = box_metrics.class_result(idx)
        per_class[str(metrics.names[int(class_id)])] = {
            "class_id": int(class_id), "precision": float(p), "recall": float(r),
            "map50": float(ap50), "map50_95": float(ap),
        }
    speeds = getattr(metrics, "speed", {}) or {}
    inference_ms = speeds.get("inference")
    evaluation = {
        "model": "YOLO26n",
        "checkpoint": str(best),
        "evaluation_split": "test",
        "test_images": verification["splits"]["test"]["images"],
        "precision": _metric_value(result_dict, "metrics/precision(B)"),
        "recall": _metric_value(result_dict, "metrics/recall(B)"),
        "map50": _metric_value(result_dict, "metrics/mAP50(B)"),
        "map50_95": _metric_value(result_dict, "metrics/mAP50-95(B)"),
        "per_class": per_class,
        "inference_ms_per_image": float(inference_ms) if inference_ms is not None else None,
        "checkpoint_size_bytes": best.stat().st_size,
        "checkpoint_size_mb": best.stat().st_size / (1024 * 1024),
        "confusion_matrix": str(evaluation_dir / "confusion_matrix.png") if (evaluation_dir / "confusion_matrix.png").is_file() else None,
        "annotation_quality_warning": "Provisional: test split includes 9 empty label files among images previously visually screened as likely containing targets.",
        "test_used_for_training_or_selection": False,
    }
    report_dir = PROJECT_ROOT / "reports" / "yolo"
    atomic_write_json(report_dir / "evaluation.json", evaluation)
    (report_dir / "detection_report.txt").write_text(_format_report(evaluation), encoding="utf-8")
    figure_dir = PROJECT_ROOT / "reports" / "figures" / "yolo"
    figure_dir.mkdir(parents=True, exist_ok=True)
    source_cm = evaluation_dir / "confusion_matrix.png"
    if source_cm.is_file():
        shutil.copy2(source_cm, figure_dir / "confusion_matrix.png")
    _export_samples(best_model, dataset_root, settings, report_dir, figure_dir)
    training_record["evaluation"] = evaluation
    atomic_write_json(run_json, training_record)
    return {"training": training_record, "evaluation": evaluation}


def _completed_epoch_count(run_dir: Path) -> int:
    csv = run_dir / "results.csv"
    if not csv.is_file():
        return 0
    return max(0, sum(1 for line in csv.read_text(encoding="utf-8").splitlines() if line.strip()) - 1)


def _format_report(data: dict) -> str:
    lines = [
        "YOLO26n Object Detection Evaluation",
        "=====================================",
        f"Split: {data['evaluation_split']} ({data['test_images']} images)",
        f"Precision: {data['precision']}", f"Recall: {data['recall']}",
        f"mAP@50: {data['map50']}", f"mAP@50-95: {data['map50_95']}",
        f"Inference: {data['inference_ms_per_image']} ms/image",
        f"Best checkpoint size: {data['checkpoint_size_mb']:.2f} MiB",
        "", "Per-class metrics (class, precision, recall, mAP50, mAP50-95):",
    ]
    for name, row in data["per_class"].items():
        lines.append(f"- {name}: {row['precision']:.4f}, {row['recall']:.4f}, {row['map50']:.4f}, {row['map50_95']:.4f}")
    lines.extend(["", "Limitations:", f"- {data['annotation_quality_warning']}", "- Evaluation used the test split only after model selection."])
    return "\n".join(lines) + "\n"


def _plot_training_history(csv_path: Path, figure_dir: Path) -> None:
    if not csv_path.is_file():
        return
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/aerial-mpl-cache")
    import matplotlib.pyplot as plt
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return
    figure_dir.mkdir(parents=True, exist_ok=True)
    columns = rows[0].keys()
    groups = [
        ("Loss", [c for c in columns if "loss" in c.lower()]),
        ("Detection metrics", [c for c in columns if any(s in c.lower() for s in ("precision", "recall", "map50"))]),
    ]
    for title, keys in groups:
        if not keys:
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        for key in keys:
            values = []
            for row in rows:
                try:
                    values.append(float(row[key]))
                except (TypeError, ValueError):
                    values.append(float("nan"))
            ax.plot(range(1, len(values) + 1), values, label=key.strip())
        ax.set(title=f"YOLO26n {title} by epoch", xlabel="Epoch")
        ax.legend(fontsize="small", loc="best")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(figure_dir / ("training_losses.png" if title == "Loss" else "training_metrics.png"), dpi=150)
        plt.close(fig)


def _export_samples(model, dataset_root: Path, settings: dict, report_dir: Path, figure_dir: Path) -> None:
    from src.dataset_validation import IMAGE_EXTENSIONS
    images = sorted(p for p in (dataset_root / "test" / "images").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)[:12]
    output = report_dir / "sample_predictions"
    results = model.predict(
        source=[str(p) for p in images], imgsz=int(settings["imgsz"]),
        device=settings["device"], save=True, project=str(report_dir),
        name="sample_predictions", exist_ok=True, verbose=False,
    )
    records = prediction_records(results)
    atomic_write_json(output / "predictions.json", {"samples": records})
    for path in output.glob("*.jpg"):
        shutil.copy2(path, figure_dir / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "yolo_training.yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from the saved interrupted last.pt checkpoint")
    args = parser.parse_args()
    outcome = run(args.config.resolve(), args.resume)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
