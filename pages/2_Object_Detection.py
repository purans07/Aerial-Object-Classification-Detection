import pandas as pd
import streamlit as st

from src.app_utils import png_bytes, run_detection_workflow
from src.app_mode import get_application_mode, model_error_message
from src.ui_components import page_header
from src.utils import PROJECT_ROOT


page_header(
    "Object detection",
    "Locate Bird and Drone objects, inspect confidence and coordinates, and export an annotated PNG.",
    "Inference workspace",
)
public_demo = get_application_mode() == "public_demo"
processing_notice = "Uploaded images are sent to this hosted app and processed on its CPU server." if public_demo else "YOLO26n runs locally on CPU."
st.markdown(f"<div class='av-callout'>{processing_notice} Results are model predictions; detection evaluation remains provisional while empty labels await human review.</div>", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading YOLO26n on CPU…")
def get_model():
    from src.inference import load_yolo_model

    return load_yolo_model(PROJECT_ROOT / "models/yolo/phase5_yolo26n_cpu/weights/best.pt")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="detection_upload")
confidence = st.slider("Confidence threshold", 0.05, 0.95, float(st.session_state.get("detection_default_confidence", 0.25)), 0.05, key="detection_confidence")

if file is None:
    st.info("Choose a JPG, JPEG, or PNG image to begin. Images up to 15 MB are supported.")
else:
    try:
        with st.spinner("Running YOLO26n inference…"):
            original, result = run_detection_workflow(file, get_model(), confidence, st.session_state)
        detections = result["detections"]
        birds = sum(item["class_name"].lower() == "bird" for item in detections)
        drones = sum(item["class_name"].lower() == "drone" for item in detections)
        left, right = st.columns(2)
        with left:
            st.markdown("#### Original image")
            st.image(original, caption=f"{file.name} · {original.width} × {original.height}", width="stretch")
        with right:
            st.markdown("#### Annotated result")
            st.image(result["annotated_image"], caption="YOLO26n prediction overlay", width="stretch")
            st.download_button(
                "Download annotated PNG",
                png_bytes(result["annotated_image"]),
                file_name="aerialvision_detections.png",
                mime="image/png",
                width="stretch",
            )
        m1, m2, m3 = st.columns(3)
        m1.metric("Detections", len(detections))
        m2.metric("Bird", birds)
        m3.metric("Drone", drones)
        if detections:
            st.markdown("#### Detection details")
            details = [{
                "Class": item["class_name"].title(),
                "Confidence": item["confidence"],
                "x1": round(item["xyxy"][0], 1), "y1": round(item["xyxy"][1], 1),
                "x2": round(item["xyxy"][2], 1), "y2": round(item["xyxy"][3], 1),
            } for item in detections]
            st.dataframe(
                pd.DataFrame(details), hide_index=True, width="stretch",
                column_config={"Confidence": st.column_config.ProgressColumn("Confidence", format="%.1%", min_value=0, max_value=1)},
            )
        else:
            st.info("No objects met this confidence threshold. Adjust the threshold to explore lower-confidence predictions.")
    except FileNotFoundError as exc:
        st.error(model_error_message("YOLO26n", exc, public_demo))
    except ImportError as exc:
        st.error(model_error_message("YOLO26n", exc, public_demo))
    except ValueError as exc:
        st.error(f"The image could not be processed: {exc}")
    except (OSError, RuntimeError, KeyError) as exc:
        message = "The uploaded image or YOLO26n model could not be processed. Check the image and deployment logs." if public_demo else f"The image could not be processed: {exc}"
        st.error(message)

with st.expander("Model and evaluation notes"):
    st.write("YOLO26n · 320 px training size · CPU inference · Bird and Drone classes")
    st.caption("Evaluation scores are provisional: 81 empty labels remain unresolved, including 9 in the held-out test split.")
