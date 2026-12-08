import json

import pandas as pd
import streamlit as st

from src.ui_components import page_header
from src.utils import PROJECT_ROOT


page_header(
    "Reports and artifacts",
    "Browse and download the project's saved dataset inspections, evaluation reports, annotation audits, and figures.",
    "Documentation",
)

root_report = PROJECT_ROOT / "DATASET_INSPECTION_REPORT.md"
report_root = PROJECT_ROOT / "reports"
allowed = {".md", ".txt", ".json", ".csv", ".png", ".jpg", ".jpeg"}
files = [path for path in report_root.rglob("*") if path.is_file() and path.suffix.lower() in allowed]
if root_report.is_file(): files.append(root_report)
files = sorted(files, key=lambda path: str(path.relative_to(PROJECT_ROOT)).lower())

def category(path):
    relative = str(path.relative_to(PROJECT_ROOT)).lower()
    if "annotation_audit" in relative or "human_review" in relative:
        return "Annotation audit and human review"
    if "yolo" in relative:
        return "Object detection"
    if "mobilenet" in relative or "custom_cnn" in relative or "model_comparison" in relative:
        return "Classification and model comparison"
    if "figure" in relative or "inspection" in relative or "dataset" in relative:
        return "Dataset inspection and preprocessing"
    return "Project reports"

categories = sorted({category(path) for path in files})
if not files:
    st.info("No report files are available in the project yet.")
else:
    selected_category = st.selectbox("Report collection", categories)
    options = [path for path in files if category(path) == selected_category]
    chosen = st.selectbox("Report file", options, format_func=lambda path: str(path.relative_to(PROJECT_ROOT)))
    relative = str(chosen.relative_to(PROJECT_ROOT))
    st.caption(f"{relative} · {chosen.stat().st_size:,} bytes")
    if chosen.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        st.image(str(chosen), caption=chosen.name, width="stretch")
    elif chosen.suffix.lower() == ".json":
        payload = json.loads(chosen.read_text(encoding="utf-8"))
        st.json(payload)
    elif chosen.suffix.lower() == ".csv":
        try:
            st.dataframe(pd.read_csv(chosen), width="stretch", hide_index=True)
        except (ValueError, UnicodeError) as exc:
            st.warning(f"Could not preview this CSV: {exc}")
    else:
        text = chosen.read_text(encoding="utf-8", errors="replace")
        if chosen.suffix.lower() == ".md":
            st.markdown(text)
        else:
            st.code(text[:100_000], language="text")
            if len(text) > 100_000: st.caption("Preview limited to the first 100,000 characters.")
    st.download_button(
        "Download selected report",
        chosen.read_bytes(),
        file_name=chosen.name,
        mime={".json": "application/json", ".csv": "text/csv", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".md": "text/markdown"}.get(chosen.suffix.lower(), "text/plain"),
        width="stretch",
    )
