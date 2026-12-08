"""Human-in-the-loop workspace for the empty YOLO annotation queue."""
import csv
from pathlib import Path

import pandas as pd
from PIL import Image
import streamlit as st

from src.ui_components import page_header
from src.utils import PROJECT_ROOT
from src.yolo_human_review import (
    OBJECT_CLASSES,
    OBJECT_PRESENCE,
    REVIEW_STATUSES,
    corrected_label_path,
    initialize_human_review,
    parse_yolo_label_text,
    save_review_decision,
)


page_header(
    "YOLO annotation review",
    "Inspect each source image and its original label, record an independent human decision, and save confirmed boxes to a separate split-specific copy.",
    "Human review · AI screening is context only",
)
st.warning("AI-screened guesses are not decisions. The original images and YOLO labels are read-only. No case is approved until a human reviewer records and saves a decision.")

AUDIT_DIR = PROJECT_ROOT / "reports/yolo/annotation_audit"
DATASET_ROOT = PROJECT_ROOT / "object_detection_Dataset"
review_csv, all_rows = initialize_human_review(AUDIT_DIR)
with (AUDIT_DIR / "empty_annotation_audit.csv").open(encoding="utf-8", newline="") as stream:
    ai_screening = {(item["dataset_split"], item["image_filename"]): item for item in csv.DictReader(stream)}

total = len(all_rows)
reviewed = [row for row in all_rows if row["Human review status"] not in {"Pending", "Uncertain"}]
pending = [row for row in all_rows if row["Human review status"] == "Pending"]
uncertain = [row for row in all_rows if row["Human review status"] == "Uncertain"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Queue", total)
c2.metric("Reviewed", len(reviewed))
c3.metric("Pending", len(pending))
c4.metric("Uncertain", len(uncertain))
st.progress((len(reviewed) + len(uncertain)) / total if total else 0, text=f"Human review progress · {len(reviewed) + len(uncertain)} of {total} final decisions")

split_counts = []
for split in ("train", "valid", "test"):
    entries = [row for row in all_rows if row["Dataset split"] == split]
    split_counts.append({
        "Split": {"train": "Train", "valid": "Validation", "test": "Test"}[split],
        "Queue": len(entries),
        "Reviewed": sum(row["Human review status"] not in {"Pending", "Uncertain"} for row in entries),
        "Pending": sum(row["Human review status"] == "Pending" for row in entries),
        "Uncertain": sum(row["Human review status"] == "Uncertain" for row in entries),
    })
with st.expander("Progress by dataset split", expanded=False):
    st.dataframe(pd.DataFrame(split_counts).set_index("Split"), width="stretch")
st.caption(f"Persistent review queue: `{review_csv.relative_to(PROJECT_ROOT)}`")

filters = st.columns([1, 1, 2])
with filters[0]:
    split_filter = st.selectbox("Dataset split", ["All splits", "train", "valid", "test"], key="review_split_filter")
with filters[1]:
    state_filter = st.selectbox("Review status", ["All statuses", "Pending", "Reviewed", "Uncertain"], key="review_state_filter")
filtered = [row for row in all_rows if split_filter == "All splits" or row["Dataset split"] == split_filter]
if state_filter == "Pending":
    filtered = [row for row in filtered if row["Human review status"] == "Pending"]
elif state_filter == "Reviewed":
    filtered = [row for row in filtered if row["Human review status"] not in {"Pending", "Uncertain"}]
elif state_filter == "Uncertain":
    filtered = [row for row in filtered if row["Human review status"] == "Uncertain"]

if not filtered:
    st.info("No queue items match these filters.")
else:
    choice_labels = [f"{row['Dataset split']} / {row['Image filename']}" for row in filtered]
    selection_key = f"review_item_{split_filter}_{state_filter}"
    if st.session_state.get(selection_key) not in choice_labels:
        st.session_state[selection_key] = choice_labels[0]
    navigation = st.columns([1, 2, 1])
    current_index = choice_labels.index(st.session_state[selection_key])
    with navigation[0]:
        if st.button("Previous image", disabled=current_index == 0, width="stretch"):
            st.session_state[selection_key] = choice_labels[current_index - 1]
            st.rerun()
    with navigation[2]:
        if st.button("Next image", disabled=current_index == len(choice_labels) - 1, width="stretch"):
            st.session_state[selection_key] = choice_labels[current_index + 1]
            st.rerun()
    with navigation[1]:
        selected = st.selectbox("Review queue item", choice_labels, key=selection_key, label_visibility="collapsed")
    row = filtered[choice_labels.index(selected)]
    ai_row = ai_screening.get((row["Dataset split"], row["Image filename"]), {})

    def checked_project_path(relative: str) -> Path:
        path = (DATASET_ROOT / relative).resolve()
        if not path.is_relative_to(DATASET_ROOT.resolve()):
            raise ValueError("Audit path resolves outside the dataset root")
        return path

    try:
        image_path = checked_project_path(row["Image path"])
        label_path = checked_project_path(row["Label path"])
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with st.expander("AI visual-screen context · not a reviewer decision"):
            st.write(f"Suspected Bird: {ai_row.get('suspected_bird_presence', 'not recorded')}")
            st.write(f"Suspected Drone: {ai_row.get('suspected_drone_presence', 'not recorded')}")
            st.write(ai_row.get("audit_notes", ""))
        image_col, label_col = st.columns([1.2, 1])
        with image_col:
            zoom = st.slider("Image display width", 320, 1200, min(max(image.width, 320), 900), 40, key=f"review_zoom_{row['Dataset split']}_{row['Label filename']}")
            st.image(image, caption=f"{row['Image filename']} · native size {image.width} × {image.height}", width=zoom)
            st.download_button("Download original-resolution image", image_path.read_bytes(), file_name=row["Image filename"], mime="image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png")
        with label_col:
            st.markdown("#### Original annotation · read-only")
            original_label = label_path.read_text(encoding="utf-8")
            st.code(original_label.strip() or "Empty YOLO label", language="text")
            st.caption(f"`{row['Label path']}` · original source")
            st.markdown("#### Review decision")
            st.caption(f"Current status: **{row['Human review status']}**")
    except (OSError, UnicodeError, ValueError) as exc:
        st.error(f"Could not read this image and label pair: {exc}")
        st.stop()

    status_options = ["Select a decision"] + [status for status in REVIEW_STATUSES if status != "Pending"]
    d1, d2, d3 = st.columns(3)
    with d1:
        status = st.selectbox("Human review decision", status_options, index=status_options.index(row["Human review status"]) if row["Human review status"] in status_options else 0, key=f"decision_{row['Dataset split']}_{row['Label filename']}")
    with d2:
        present = st.selectbox("Object present", OBJECT_PRESENCE, index=OBJECT_PRESENCE.index(row["Object present"]) if row["Object present"] in OBJECT_PRESENCE else 2, key=f"presence_{row['Dataset split']}_{row['Label filename']}")
    with d3:
        object_class = st.selectbox("Object class", OBJECT_CLASSES, index=OBJECT_CLASSES.index(row["Object class"]) if row["Object class"] in OBJECT_CLASSES else 4, key=f"class_{row['Dataset split']}_{row['Label filename']}")
    notes = st.text_area("Reviewer notes", value=row.get("Reviewer notes", ""), key=f"notes_{row['Dataset split']}_{row['Label filename']}", help="Record evidence, object extent, occlusion, or why the image remains uncertain.")

    correction_path = corrected_label_path(AUDIT_DIR, row["Dataset split"], row["Label filename"])
    box_records = []
    if correction_path.is_file():
        try:
            box_records = parse_yolo_label_text(correction_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            st.error(f"Existing separate correction is invalid: {exc}")
    st.markdown("#### Bounding boxes")
    st.caption("Enter one row per object only for Missing annotation. YOLO class IDs: 0 = Bird, 1 = Drone. x_center, y_center, width, and height are normalized to [0, 1].")
    edited_boxes = st.data_editor(
        pd.DataFrame(box_records, columns=["class_id", "x_center", "y_center", "width", "height"]),
        num_rows="dynamic", hide_index=True, width="stretch",
        key=f"boxes_{row['Dataset split']}_{row['Label filename']}",
        column_config={
            "class_id": st.column_config.NumberColumn("class_id · 0 Bird / 1 Drone", min_value=0, max_value=1, step=1),
            "x_center": st.column_config.NumberColumn("x_center", min_value=0.0, max_value=1.0, step=0.01),
            "y_center": st.column_config.NumberColumn("y_center", min_value=0.0, max_value=1.0, step=0.01),
            "width": st.column_config.NumberColumn("width", min_value=0.0, max_value=1.0, step=0.01),
            "height": st.column_config.NumberColumn("height", min_value=0.0, max_value=1.0, step=0.01),
        },
    )
    if status == "Already correctly annotated":
        st.info("This decision can approve only an existing separate corrected-label copy after the reviewer has checked it.")
    elif status != "Missing annotation" and len(edited_boxes):
        st.warning("Clear the box table for Confirmed negative or Uncertain decisions. Such decisions must not save boxes.")

    will_replace = correction_path.exists() and status == "Missing annotation"
    will_remove = correction_path.exists() and status in {"Confirmed negative", "Uncertain"}
    confirm_change = True
    if will_replace or will_remove:
        action = "replace" if will_replace else "remove"
        confirm_change = st.checkbox(f"Confirm that saving will {action} this separate corrected annotation copy", key=f"confirm_correction_change_{row['Dataset split']}_{row['Label filename']}_{status}")

    save_col, note_col = st.columns([1, 3])
    with save_col:
        save_clicked = st.button("Save human decision", type="primary", width="stretch")
    with note_col:
        st.caption("Saving updates the review CSV. Missing-annotation boxes are written only to corrected_labels/<split>/; the source label stays untouched.")
    if save_clicked:
        try:
            if not confirm_change:
                raise ValueError("Confirm the separate correction change before saving this decision.")
            decision = {"review_status": status, "object_present": present, "object_class": object_class, "reviewer_notes": notes}
            box_rows = edited_boxes.to_dict(orient="records")
            if status == "Already correctly annotated":
                box_rows = []
            save_review_decision(AUDIT_DIR, all_rows, row["Image filename"], row["Dataset split"], decision, box_rows)
            st.success("Human decision saved to the review queue. Source images and labels remain read-only.")
            st.rerun()
        except (KeyError, OSError, ValueError) as exc:
            st.error(str(exc))

with st.expander("Human review history", expanded=False):
    history_rows = [row for row in all_rows if row["Human review status"] != "Pending"]
    if history_rows:
        st.dataframe(pd.DataFrame([{key: row[key] for key in ("Dataset split", "Image filename", "Human review status", "Object present", "Object class", "Bounding box review status", "Reviewer notes")} for row in history_rows]), width="stretch", hide_index=True)
    else:
        st.caption("No final human decisions have been saved yet.")
