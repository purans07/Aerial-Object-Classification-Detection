"""Generate dataset exploration charts and representative sample figures (Pillow only)."""
from __future__ import annotations
import argparse
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageOps
from src.dataset_validation import IMAGE_EXTENSIONS, validate_classification_dataset, validate_yolo_dataset
from src.utils import CLASSIFICATION_ROOT, DETECTION_ROOT, FIGURES_DIR, load_rgb


def _font(size=16):
    try: return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError: return ImageFont.load_default()


def class_distribution(root: Path, out: Path) -> None:
    width, height = 900, 520; image = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(image)
    draw.text((25, 18), "Classification class distribution", fill="black", font=_font(25))
    counts = {split: [sum(1 for p in (root / split / name).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
                      for name in ("bird", "drone")] for split in ("train", "valid", "test")}
    colors = ["#2563eb", "#16a34a", "#f97316"]; maxv = max(max(v) for v in counts.values()); left, top, plot_w, plot_h = 85, 90, 760, 340
    draw.line((left, top, left, top+plot_h), fill="#333", width=2); draw.line((left, top+plot_h, left+plot_w, top+plot_h), fill="#333", width=2)
    for tick in range(0, maxv+1, 500):
        y = top + plot_h - int(tick/maxv*plot_h); draw.line((left, y, left+plot_w, y), fill="#ddd"); draw.text((25,y-9), str(tick), fill="#555", font=_font(13))
    for i, split in enumerate(("train", "valid", "test")):
        center = left + (i+0.5)*plot_w/3
        for j, label in enumerate(("Bird", "Drone")):
            value = counts[split][j]; bh = int(value/maxv*plot_h); x = int(center-52+j*52); y = top+plot_h-bh
            draw.rectangle((x,y,x+38,top+plot_h), fill=colors[i]); draw.text((x-2,y-22), str(value), fill="black", font=_font(12))
        draw.text((center-25, top+plot_h+12), split, fill="#222", font=_font(16))
    legend_y=470
    for i, split in enumerate(("train", "valid", "test")):
        x=250+i*140; draw.rectangle((x,legend_y,x+18,legend_y+18),fill=colors[i]); draw.text((x+25,legend_y),split,fill="#222",font=_font(14))
    image.save(out / "class_distribution.png")


def sample_grid(root: Path, split: str, out: Path, seed: int = 42, n_per_class: int = 4) -> None:
    rng=random.Random(seed); thumb=190; gap=12; label_h=28
    canvas=Image.new("RGB",(n_per_class*(thumb+gap)+gap,2*(thumb+label_h+gap)+gap),"white"); draw=ImageDraw.Draw(canvas)
    for row,name in enumerate(("bird","drone")):
        paths=[p for p in (root/split/name).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        chosen=rng.sample(paths,min(n_per_class,len(paths)))
        for col,path in enumerate(chosen):
            im=load_rgb(path); im.thumbnail((thumb,thumb)); x=gap+col*(thumb+gap); y=gap+row*(thumb+label_h+gap)
            canvas.paste(im,(x,y)); draw.rectangle((x,y,x+thumb,y+thumb),outline="#aaa"); draw.text((x,y+thumb+2),f"{name}: {path.name[:20]}",fill="#111",font=_font(12))
    draw.text((gap,canvas.height-24),f"{split.title()} samples • seed {seed}",fill="#111",font=_font(15)); canvas.save(out/f"{split}_samples.png")


def dimension_distribution(root: Path, out: Path) -> None:
    dims=[]
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                with Image.open(p) as im: dims.append(im.size)
            except Exception: pass
    w,h=900,560; image=Image.new("RGB",(w,h),"white"); d=ImageDraw.Draw(image); d.text((25,18),f"Image dimension distribution ({len(dims)} images)",fill="black",font=_font(24))
    maxw=max(x for x,y in dims); maxh=max(y for x,y in dims); left,top,pw,ph=75,80,790,420
    d.line((left,top,left,top+ph),fill="#333",width=2); d.line((left,top+ph,left+pw,top+ph),fill="#333",width=2)
    for x,y in dims:
        px=left+int(x/maxw*pw); py=top+ph-int(y/maxh*ph); d.ellipse((px-2,py-2,px+2,py+2),fill="#2563eb")
    d.text((left+pw//2,top+ph+20),f"Width (pixels, max {maxw})",fill="#333",font=_font(15)); d.text((5,top+8),f"Height max {maxh}",fill="#333",font=_font(13)); image.save(out/"image_dimension_distribution.png")


def augmentation_comparison(root: Path, out: Path, seed: int = 42) -> None:
    rng=random.Random(seed); files=[p for p in (root/"train"/"bird").iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    original=load_rgb(rng.choice(files)).resize((224,224)); augmented=ImageOps.mirror(original) if rng.random()<0.5 else original.copy()
    augmented=augmented.rotate(rng.uniform(-12,12),resample=Image.Resampling.BILINEAR,fillcolor=(0,0,0))
    # Small centered crop/resize approximates the configured zoom and translation for illustration.
    margin=rng.randint(0,14); l=max(0,margin+rng.randint(-8,8)); t=max(0,margin+rng.randint(-8,8)); r=min(224,224-margin+rng.randint(-8,8)); b=min(224,224-margin+rng.randint(-8,8))
    if r-l>20 and b-t>20: augmented=augmented.crop((l,t,r,b)).resize((224,224))
    augmented=ImageEnhance.Brightness(augmented).enhance(rng.uniform(.82,1.18))
    canvas=Image.new("RGB",(500,290),"white"); canvas.paste(original,(15,25)); canvas.paste(augmented,(260,25)); d=ImageDraw.Draw(canvas)
    d.text((15,260),"Resized original",fill="black",font=_font(16)); d.text((260,260),"Example training augmentation",fill="black",font=_font(16)); canvas.save(out/"original_vs_augmented.png")


def create_visualizations(classification_root: Path = CLASSIFICATION_ROOT, out_dir: Path = FIGURES_DIR, seed: int = 42) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True); class_distribution(classification_root,out_dir)
    for split in ("train","valid","test"): sample_grid(classification_root,split,out_dir,seed)
    dimension_distribution(classification_root,out_dir); augmentation_comparison(classification_root,out_dir,seed)
    return sorted(out_dir.glob("*.png"))


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--classification-root",type=Path,default=CLASSIFICATION_ROOT); parser.add_argument("--detection-root",type=Path,default=DETECTION_ROOT); parser.add_argument("--figures",type=Path,default=FIGURES_DIR); parser.add_argument("--seed",type=int,default=42); args=parser.parse_args()
    print("Classification:",validate_classification_dataset(args.classification_root)); print("Detection:",validate_yolo_dataset(args.detection_root)); print("Figures:",create_visualizations(args.classification_root,args.figures,args.seed))
if __name__=="__main__": main()
