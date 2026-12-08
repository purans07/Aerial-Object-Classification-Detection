"""AerialVision AI Streamlit application entry point and navigation."""
import streamlit as st

from src.ui_components import apply_app_styles
from src.utils import PROJECT_ROOT

st.set_page_config(
    page_title="AerialVision AI",
    page_icon=":material/visibility:",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_app_styles()
st.logo(str(PROJECT_ROOT / "assets/aerialvision_logo.svg"), size="large")

pages = {
    "Workspace": [
        st.Page("pages/0_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("pages/1_Image_Classification.py", title="Classification", icon=":material/image_search:"),
        st.Page("pages/2_Object_Detection.py", title="Object Detection", icon=":material/center_focus_strong:"),
    ],
    "Data": [
        st.Page("pages/4_YOLO_Annotation_Review.py", title="Annotation Review", icon=":material/rule:"),
        st.Page("pages/5_Dataset_Explorer.py", title="Dataset Explorer", icon=":material/database:"),
    ],
    "Insights": [
        st.Page("pages/3_Model_Comparison.py", title="Model Performance", icon=":material/monitoring:"),
        st.Page("pages/6_Prediction_History.py", title="Prediction History", icon=":material/history:"),
        st.Page("pages/7_Reports.py", title="Reports", icon=":material/description:"),
    ],
    "System": [
        st.Page("pages/8_Settings.py", title="Settings", icon=":material/settings:"),
    ],
}
page = st.navigation(pages, position="sidebar", expanded=True)
page.run()
