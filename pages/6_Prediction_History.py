import pandas as pd
import streamlit as st

from src.app_utils import history_rows
from src.ui_components import page_header


page_header(
    "Prediction history",
    "Review predictions saved in this browser session. History is private to the current Streamlit session and is not written to disk.",
    "Activity",
)
history = st.session_state.get("prediction_history", [])
if not history:
    st.session_state["confirm_clear_history"] = False
    st.info("No predictions in this session yet. Results appear here after you classify or detect an image.")
else:
    models = sorted({row.get("model", "Unknown") for row in history})
    selected_models = st.multiselect("Filter by model", models, default=models, key="history_model_filter")
    selected = [row for row in history if row.get("model", "Unknown") in selected_models]
    st.caption(f"Showing {len(selected)} of {len(history)} saved events · maximum history: 50")
    st.dataframe(pd.DataFrame(history_rows(selected)), width="stretch", hide_index=True)
    st.markdown("#### Result previews")
    for index, row in enumerate(selected):
        classes = ", ".join(row.get("classes", [])) or "No detections"
        confidence = row.get("confidence") or []
        if isinstance(confidence, dict): confidence = confidence.values()
        elif isinstance(confidence, (int, float)): confidence = [confidence]
        score_text = ", ".join(f"{float(value):.1%}" for value in confidence) or "—"
        with st.expander(f"{row.get('filename', 'Image')} · {row.get('model', 'Unknown')} · {row.get('timestamp', '')}"):
            left, right = st.columns([1, 2])
            with left:
                preview = row.get("preview_jpeg")
                if preview:
                    st.image(preview, caption="Session preview", width="stretch")
                    st.download_button("Download preview", preview, file_name=f"preview_{row.get('filename', 'image')}.jpg", mime="image/jpeg", key=f"history_preview_{index}_{row.get('event_id')}")
                else:
                    st.caption("No result preview was retained for this earlier event.")
            with right:
                st.write(f"**Result:** {classes}")
                st.write(f"**Confidence:** {score_text}")
                st.write(f"**Model:** {row.get('model', 'Unknown')}")
    st.divider()
    if "confirm_clear_history" not in st.session_state:
        st.session_state.confirm_clear_history = False
    confirm = st.checkbox("Confirm clearing this session's prediction history", key="confirm_clear_history")
    if st.button("Clear session history", disabled=not confirm, type="secondary"):
        st.session_state["prediction_history"] = []
        st.session_state["_last_prediction_event"] = None
        st.rerun()
