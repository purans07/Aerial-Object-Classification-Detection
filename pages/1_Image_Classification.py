import streamlit as st

from src.app_utils import append_history, uploaded_image_event_id, validate_upload
from src.app_mode import get_application_mode, model_error_message
from src.ui_components import page_header


page_header(
    "Image classification",
    "Classify an aerial image as Bird or Drone with the saved MobileNetV2 checkpoint.",
    "Inference workspace",
)
public_demo = get_application_mode() == "public_demo"
processing_notice = "Uploaded images are sent to this hosted app and processed on its CPU server." if public_demo else "Images are processed locally."
st.markdown(f"<div class='av-callout'>{processing_notice} JPG, JPEG, and PNG files up to 15 MB are supported.</div>", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading MobileNetV2 on CPU…")
def get_model():
    from src.inference import load_mobilenet_checkpoint

    return load_mobilenet_checkpoint()

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="classification_upload")
if file is None:
    st.info("Choose an image to start. The original file remains unchanged.")
else:
    try:
        from src.inference import predict_classification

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
    except FileNotFoundError as exc:
        st.error(model_error_message("MobileNetV2", exc, public_demo))
    except ImportError as exc:
        st.error(model_error_message("MobileNetV2", exc, public_demo))
    except ValueError as exc:
        st.error(f"The image could not be classified: {exc}")
    except (OSError, RuntimeError, KeyError) as exc:
        message = "The uploaded image or MobileNetV2 model could not be processed. Check the image and deployment logs." if public_demo else f"The image could not be classified: {exc}"
        st.error(message)

with st.expander("Model details"):
    st.write("MobileNetV2 · ImageNet initialization · 224 × 224 RGB input · CPU inference")
    st.caption("The checkpoint is loaded once per app session. No training occurs in this workspace.")
