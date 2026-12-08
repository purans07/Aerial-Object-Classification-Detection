import streamlit as st

from src.app_utils import append_history, uploaded_image_event_id, validate_upload
from src.inference import load_mobilenet_checkpoint, predict_classification
from src.ui_components import page_header


page_header(
    "Image classification",
    "Classify an aerial image as Bird or Drone with the saved MobileNetV2 checkpoint.",
    "Inference workspace",
)
st.markdown("<div class='av-callout'>Images are processed locally. JPG, JPEG, and PNG files up to 15 MB are supported.</div>", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading MobileNetV2 on CPU…")
def get_model():
    return load_mobilenet_checkpoint()

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="classification_upload")
if file is None:
    st.info("Choose an image to start. The original file remains unchanged.")
else:
    try:
        image = validate_upload(file)
        left, right = st.columns([1.05, 1])
        with left:
            st.image(image, caption=f"{file.name} · {image.width} × {image.height}", width="stretch")
        with st.spinner("Running MobileNetV2 inference…"):
            result = predict_classification(image, get_model())
        append_history(
            st.session_state,
            file.name,
            "MobileNetV2",
            [result["predicted_class"]],
            {result["predicted_class"]: result["confidence"]},
            event_id=uploaded_image_event_id(file, "MobileNetV2"),
            preview_image=image,
        )
        with right:
            st.markdown("#### Prediction")
            m1, m2 = st.columns(2)
            m1.metric("Predicted class", result["predicted_class"])
            m2.metric("Confidence", f"{result['confidence']:.1%}")
            st.markdown("#### Class probabilities")
            st.bar_chart(result["probabilities"], horizontal=True, color="#2563eb")
            st.caption("Scores show the model's class probabilities for this image; they are not a ground-truth assessment.")
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        st.error(f"The image could not be classified: {exc}")

with st.expander("Model details"):
    st.write("MobileNetV2 · ImageNet initialization · 224 × 224 RGB input · CPU inference")
    st.caption("The checkpoint is loaded once per app session. No training occurs in this workspace.")
