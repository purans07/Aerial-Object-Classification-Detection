"""AerialVision AI Streamlit application entry point and navigation."""
import streamlit as st

from src.app_mode import get_application_mode, navigation_specs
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

mode = get_application_mode()
if mode == "public_demo":
    st.sidebar.info("Human Annotation Review is available only in the local application.")

specs = navigation_specs(mode)
pages = {
    section: [
        st.Page(path, title=title, icon=icon, default=(title == "Overview"))
        for path, title, icon in entries
    ]
    for section, entries in specs.items()
}
page = st.navigation(pages, position="sidebar", expanded=True)
page.run()
