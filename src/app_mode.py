"""Explicit local/public-demo mode selection and page navigation policy."""
from __future__ import annotations

import os
from collections.abc import Mapping

APP_MODE_ENV = "AERIALVISION_MODE"
VALID_MODES = {"local", "public_demo"}


def resolve_application_mode(
    environ: Mapping[str, str] | None = None,
    secrets: Mapping[str, str] | None = None,
) -> str:
    """Resolve mode from environment first, then Streamlit secrets, default local."""
    environ = os.environ if environ is None else environ
    selected = environ.get(APP_MODE_ENV)
    if selected is None and secrets is not None:
        selected = secrets.get(APP_MODE_ENV)
    mode = (selected or "local").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"{APP_MODE_ENV} must be 'local' or 'public_demo', got {mode!r}")
    return mode


def get_application_mode() -> str:
    """Read the mode from process configuration and optional Streamlit secrets."""
    selected = os.environ.get(APP_MODE_ENV)
    if selected is not None:
        return resolve_application_mode({APP_MODE_ENV: selected})

    import streamlit as st
    from streamlit.errors import StreamlitSecretNotFoundError

    try:
        secret_value = st.secrets.get(APP_MODE_ENV)
    except StreamlitSecretNotFoundError:
        secret_value = None
    return resolve_application_mode({}, {APP_MODE_ENV: secret_value} if secret_value else {})


def navigation_specs(mode: str) -> dict[str, list[tuple[str, str, str]]]:
    """Return page specs, omitting the file-writing review tool in public mode."""
    mode = resolve_application_mode({APP_MODE_ENV: mode})
    data_pages = []
    if mode == "local":
        data_pages.append(("pages/4_YOLO_Annotation_Review.py", "Annotation Review", ":material/rule:"))
    data_pages.append(("pages/5_Dataset_Explorer.py", "Dataset Explorer", ":material/database:"))
    return {
        "Workspace": [
            ("pages/0_Overview.py", "Overview", ":material/dashboard:"),
            ("pages/1_Image_Classification.py", "Classification", ":material/image_search:"),
            ("pages/2_Object_Detection.py", "Object Detection", ":material/center_focus_strong:"),
        ],
        "Data": data_pages,
        "Insights": [
            ("pages/3_Model_Comparison.py", "Model Performance", ":material/monitoring:"),
            ("pages/6_Prediction_History.py", "Prediction History", ":material/history:"),
            ("pages/7_Reports.py", "Reports", ":material/description:"),
        ],
        "System": [("pages/8_Settings.py", "Settings", ":material/settings:")],
    }


def model_error_message(model_name: str, error: Exception, public_demo: bool) -> str:
    """Provide actionable model-load errors without exposing hosted file paths."""
    if isinstance(error, FileNotFoundError):
        return f"{model_name} checkpoint is unavailable. The deployment must include the expected inference checkpoint."
    if public_demo:
        return f"{model_name} could not load in this runtime. Check the deployment logs for dependency or checkpoint details."
    return f"{model_name} could not load: {error}"
