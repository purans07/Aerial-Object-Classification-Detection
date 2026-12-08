import streamlit as st

from src.app_mode import get_application_mode
from src.ui_components import page_header
from src.utils import PROJECT_ROOT


page_header(
    "Settings",
    "Configure supported inference preferences and review the local application environment.",
    "Application",
)
st.markdown("#### Inference preferences")
default_conf = float(st.session_state.get("detection_default_confidence", 0.25))
st.slider(
    "Default detection confidence",
    min_value=0.05,
    max_value=0.95,
    value=default_conf,
    step=0.05,
    key="detection_default_confidence",
    help="Used as the initial confidence threshold on the Object Detection page. The threshold can still be changed per prediction.",
)
st.caption("Classification uses the saved MobileNetV2 checkpoint; detection uses the saved YOLO26n checkpoint. Model selection across tasks is not configurable because the models solve different tasks.")

st.markdown("#### Appearance")
st.info("AerialVision uses its light workspace and dark navy sidebar. Per-user theme switching is not currently supported by this Streamlit app.")

st.markdown("#### Application information")
a, b, c = st.columns(3)
a.metric("Runtime", "Streamlit")
b.metric("Inference device", "CPU")
c.metric("App version", "Not configured")
public_demo = get_application_mode() == "public_demo"
if public_demo:
    st.caption("Project directory is hidden in public demo mode.")
    st.caption("Uploaded images are processed by the hosted app server. Session prediction history is held in memory and clears when the browser session ends.")
else:
    st.code(f"Project directory\n{PROJECT_ROOT}")
    st.caption("Uploaded images are processed locally. Session prediction history is held in memory and clears when the browser session ends.")

with st.expander("Model files"):
    for label, relative in (
        ("MobileNetV2", "models/mobilenet_v2/best_model.pth"),
        ("YOLO26n", "models/yolo/phase5_yolo26n_cpu/weights/best.pt"),
    ):
        path = PROJECT_ROOT / relative
        st.write(f"**{label}:** {'Available' if path.is_file() else 'Unavailable'} · `{relative}`")
