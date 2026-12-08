import csv
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.app_mode import get_application_mode
from src.ui_components import dataset_counts, page_header
from src.utils import PROJECT_ROOT


page_header(
    "Dataset explorer",
    "Inspect the extracted classification and YOLO datasets, split sizes, class balance, image dimensions, and annotation coverage.",
    "Data",
)
counts = dataset_counts()
classification_total = sum(sum(classes.values()) for classes in counts["classification"].values())
detection_total = sum(split["images"] for split in counts["detection"].values())
missing_datasets = []
if classification_total == 0:
    missing_datasets.append("classification")
if detection_total == 0:
    missing_datasets.append("object-detection")
if missing_datasets:
    if get_application_mode() == "public_demo":
        st.info("The public demo does not include original dataset files. " + " and ".join(missing_datasets).capitalize() + " data counts and live samples are unavailable here; the full explorer remains available in the local application.")
    else:
        st.info("No images were found for " + " and ".join(missing_datasets) + " data at the configured project paths.")
class_rows = []
for split in ("train", "valid", "test"):
    class_rows.append({
        "Split": {"train": "Training", "valid": "Validation", "test": "Testing"}[split],
        "Bird": counts["classification"][split]["bird"],
        "Drone": counts["classification"][split]["drone"],
    })
class_df = pd.DataFrame(class_rows).set_index("Split")
det_df = pd.DataFrame([
    {"Split": {"train": "Training", "valid": "Validation", "test": "Testing"}[split], **counts["detection"][split]}
    for split in ("train", "valid", "test")
]).set_index("Split")

tab_cls, tab_det, tab_samples = st.tabs(["Classification data", "Detection data", "Image samples"])
with tab_cls:
    total_cls = int(class_df[["Bird", "Drone"]].to_numpy().sum())
    bird, drone = st.columns(2)
    bird.metric("Classification images", f"{total_cls:,}")
    bird2, drone2 = st.columns(2)
    bird2.metric("Bird images", f"{int(class_df['Bird'].sum()):,}")
    drone2.metric("Drone images", f"{int(class_df['Drone'].sum()):,}")
    st.markdown("#### Class distribution by split")
    st.bar_chart(class_df, color=["#2563eb", "#13a89e"])
    st.dataframe(class_df, width="stretch")
with tab_det:
    total_det = int(det_df["images"].sum())
    empty = int(det_df["empty_labels"].sum())
    a, b, c = st.columns(3)
    a.metric("Detection images", f"{total_det:,}")
    b.metric("Paired label files", f"{int(det_df['labels'].sum()):,}")
    c.metric("Empty label files", f"{empty:,}", help="Human review is outstanding for the audited empty labels.")
    st.markdown("#### Images and annotation coverage")
    st.bar_chart(det_df[["images", "empty_labels"]], color=["#2563eb", "#e69a3a"])
    st.dataframe(det_df, width="stretch")
    review_csv = PROJECT_ROOT / "reports/yolo/annotation_audit/human_review.csv"
    review_rows = list(csv.DictReader(review_csv.open(encoding="utf-8", newline=""))) if review_csv.is_file() else []
    pending_reviews = sum(row.get("Human review status") == "Pending" for row in review_rows)
    st.warning(f"Empty YOLO labels are not automatically treated as confirmed negatives. The saved review queue has {pending_reviews} pending decisions out of {len(review_rows)} cases.")
    try:
        import json
        verification = json.loads((PROJECT_ROOT / "reports/yolo_dataset_verification.json").read_text(encoding="utf-8"))
        per_class = {"Bird": 0, "Drone": 0}
        for split in ("train", "valid", "test"):
            labels = PROJECT_ROOT / "object_detection_Dataset" / split / "labels"
            if labels.is_dir():
                for label in labels.glob("*.txt"):
                    for line in label.read_text(encoding="utf-8").splitlines():
                        fields = line.split()
                        if fields and fields[0] in {"0", "1"}:
                            per_class["Bird" if fields[0] == "0" else "Drone"] += 1
        st.markdown("#### Existing bounding-box annotations by class")
        st.bar_chart(per_class, color="#13a89e")
        st.caption(f"Dataset verification recorded {verification.get('exact_cross_split_duplicate_image_hash_groups', 'Not reported')} exact cross-split duplicate image groups.")
    except (OSError, ValueError):
        st.info("Saved annotation verification details are unavailable.")
with tab_samples:
    st.markdown("#### Existing dataset visualizations")
    figures = [
        ("Training image samples", "reports/figures/train_samples.png"),
        ("Validation image samples", "reports/figures/valid_samples.png"),
        ("Testing image samples", "reports/figures/test_samples.png"),
        ("Class distribution", "reports/figures/class_distribution.png"),
        ("Image dimension distribution", "reports/figures/image_dimension_distribution.png"),
    ]
    cols = st.columns(2)
    for index, (caption, relative) in enumerate(figures):
        path = PROJECT_ROOT / relative
        with cols[index % 2]:
            st.caption(caption)
            if path.is_file(): st.image(str(path), width="stretch")
            else: st.caption("Visualization not available")
    st.markdown("#### Live detection-image samples")
    sample_split = st.selectbox("Dataset split", ["train", "valid", "test"], key="explorer_sample_split")
    sample_dir = PROJECT_ROOT / "object_detection_Dataset" / sample_split / "images"
    samples = sorted(path for path in sample_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})[:6] if sample_dir.is_dir() else []
    if samples:
        sample_cols = st.columns(3)
        for index, path in enumerate(samples):
            try:
                with Image.open(path) as image:
                    sample_cols[index % 3].image(image.convert("RGB"), caption=path.name, width="stretch")
            except OSError:
                sample_cols[index % 3].warning(f"Could not open {path.name}")
    else:
        st.info("No images are available in this split.")

with st.expander("Dataset paths and interpretation"):
    if get_application_mode() == "public_demo":
        st.caption("Absolute server paths are hidden in public demo mode. Original datasets are not bundled with this deployment.")
    else:
        st.code(f"Classification: {PROJECT_ROOT / 'classification_dataset'}\nDetection: {PROJECT_ROOT / 'object_detection_Dataset'}")
    st.caption("YOLO class IDs: 0 = Bird, 1 = Drone. Split directories are train, valid, and test.")
