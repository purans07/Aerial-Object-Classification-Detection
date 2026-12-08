import csv
import json

import pandas as pd
import streamlit as st

from src.app_utils import history_rows
from src.app_mode import get_application_mode
from src.ui_components import dataset_counts, evaluation_json, local_card, page_header
from src.utils import PROJECT_ROOT


page_header(
    "Aerial intelligence, at a glance",
    "A workspace for aerial image classification, object detection, dataset exploration, and model evaluation.",
    "Overview",
)

counts = dataset_counts()
public_demo = get_application_mode() == "public_demo"
classification_total = sum(sum(classes.values()) for classes in counts["classification"].values())
detection_total = sum(split["images"] for split in counts["detection"].values())
review_path = PROJECT_ROOT / "reports/yolo/annotation_audit/human_review.csv"
review_rows = list(csv.DictReader(review_path.open(encoding="utf-8", newline=""))) if review_path.is_file() else []
reviewed = sum(row.get("Human review status") != "Pending" for row in review_rows)
pending = sum(row.get("Human review status") == "Pending" for row in review_rows)

if public_demo:
    st.info("Public demo mode is active. Human Annotation Review is available only in the local application. Uploaded images are sent to this hosted app for processing.")
missing_datasets = []
if classification_total == 0:
    missing_datasets.append("classification")
if detection_total == 0:
    missing_datasets.append("object-detection")
if missing_datasets:
    missing_names = " and ".join(missing_datasets)
    st.warning(f"The {missing_names} dataset files are not available in this deployment. Dataset counts are shown as zero; uploaded-image inference can still work when its model checkpoint loads.")

a, b, c, d = st.columns(4)
with a: local_card("Classification images", f"{classification_total:,}", "Bird and Drone · three saved splits")
with b: local_card("Detection images", f"{detection_total:,}", "YOLO images paired with label files")
with c: local_card("Object classes", "2", "Bird and Drone")
with d:
    if public_demo:
        local_card("Annotation review", "Local only", "Human review is disabled in this public demo")
    else:
        local_card("Annotation review", f"{reviewed}/{len(review_rows)}", f"{pending} pending human decisions")

st.markdown("### Project workspace")
left, right = st.columns([1.35, 1])
with left:
    st.markdown(f"""
    <div class="av-card">
      <div class="av-card-title">Project overview</div>
      <p style="font-size:1.02rem;line-height:1.6;margin:.65rem 0;color:#334155">AerialVision AI classifies aerial images as Bird or Drone and locates objects with a trained YOLO detector. {"Hosted CPU inference uses the saved project checkpoints." if public_demo else "Inference runs locally on CPU using the saved project checkpoints."}</p>
      <div style="display:flex;gap:.5rem;flex-wrap:wrap"><span class="av-status">Classification available</span><span class="av-status">Detection available</span><span class="av-status">CPU inference</span></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("#### Dataset splits")
    split_rows = []
    for split in ("train", "valid", "test"):
        split_rows.append({
            "Split": {"train": "Training", "valid": "Validation", "test": "Testing"}[split],
            "Classification": sum(counts["classification"][split].values()),
            "Detection": counts["detection"][split]["images"],
        })
    st.bar_chart(pd.DataFrame(split_rows).set_index("Split"), color=["#2563eb", "#13a89e"])
with right:
    st.markdown("#### Model availability")
    models = [
        ("Custom CNN", "models/custom_cnn/best_model.pth", "reports/custom_cnn_evaluation.json", "30 epochs · classification benchmark"),
        ("MobileNetV2", "models/mobilenet_v2/best_model.pth", "reports/mobilenet_evaluation.json", "15 epochs · classification inference"),
        ("YOLO26n", "models/yolo/phase5_yolo26n_cpu/weights/best.pt", "reports/yolo/evaluation.json", "6 epochs · detection inference"),
    ]
    for name, checkpoint, report, detail in models:
        available = (PROJECT_ROOT / checkpoint).is_file()
        evaluated = evaluation_json(report) is not None
        state = "Available · evaluated" if available and evaluated else ("Checkpoint available" if available else "Unavailable")
        st.markdown(f'<div class="av-card" style="padding:.8rem 1rem;margin:.45rem 0"><b>{name}</b><span style="float:right;color:#236747;font-size:.78rem">{state}</span><div class="av-card-caption">{detail}</div></div>', unsafe_allow_html=True)

st.markdown("### Saved evaluation highlights")
cnn = evaluation_json("reports/custom_cnn_evaluation.json")
mobile = evaluation_json("reports/mobilenet_evaluation.json")
yolo = evaluation_json("reports/yolo/evaluation.json")
e1, e2, e3 = st.columns(3)
with e1: st.metric("Custom CNN test accuracy", f"{cnn['accuracy']:.2%}" if cnn and "accuracy" in cnn else "Not evaluated")
with e2: st.metric("MobileNetV2 test accuracy", f"{mobile['accuracy']:.2%}" if mobile and "accuracy" in mobile else "Not evaluated")
with e3: st.metric("YOLO26n test mAP@50", f"{yolo['map50']:.2%}" if yolo and "map50" in yolo else "Not evaluated")
if yolo:
    st.warning(f"Saved YOLO evaluation results are provisional because 9 test-split labels were empty when evaluated. The current human-review queue has {pending} of {len(review_rows)} cases pending.")

st.markdown("### Quick actions")
actions = [
    ("Classify an image", "Upload JPG, JPEG, or PNG and review Bird/Drone probabilities.", "pages/1_Image_Classification.py", "Open classification", ":material/image_search:"),
    ("Detect objects", "Run YOLO26n and download an annotated PNG.", "pages/2_Object_Detection.py", "Open object detection", ":material/center_focus_strong:"),
]
if not public_demo:
    actions.append(("Review empty labels", f"{pending} image-label pairs are still awaiting human review.", "pages/4_YOLO_Annotation_Review.py", "Open annotation review", ":material/rule:"))
for column, (title, caption, route, link_label, icon) in zip(st.columns(len(actions)), actions):
    with column:
        st.markdown(f"**{title}**")
        st.caption(caption)
        st.page_link(route, label=link_label, icon=icon)

history = st.session_state.get("prediction_history", [])
if history:
    st.markdown("### Recent prediction activity")
    st.dataframe(history_rows(history)[:5], width="stretch", hide_index=True)
else:
    st.info("No predictions have been recorded in this session yet. Recent activity will appear here after your first classification or detection.")
