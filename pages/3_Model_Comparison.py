import pandas as pd
import streamlit as st

from src.ui_components import evaluation_json, page_header
from src.utils import PROJECT_ROOT


page_header(
    "Model performance",
    "Review saved held-out evaluation results, training curves, and per-class metrics. Missing artifacts are labeled unavailable.",
    "Evaluation and reporting",
)
cnn = evaluation_json("reports/custom_cnn_evaluation.json")
mobile = evaluation_json("reports/mobilenet_evaluation.json")
yolo = evaluation_json("reports/yolo/evaluation.json")

tab_class, tab_detect = st.tabs(["Image classification", "Object detection"])
with tab_class:
    st.markdown("#### Classification · held-out test split")
    if not cnn and not mobile:
        st.info("Classification evaluation is not available yet.")
    else:
        cols = st.columns(4)
        values = [
            ("Custom CNN accuracy", cnn.get("accuracy") if cnn else None),
            ("Custom CNN macro F1", cnn.get("macro_average", {}).get("f1_score") if cnn else None),
            ("MobileNetV2 accuracy", mobile.get("accuracy") if mobile else None),
            ("MobileNetV2 macro F1", mobile.get("macro_average", {}).get("f1_score") if mobile else None),
        ]
        for col, (label, value) in zip(cols, values):
            col.metric(label, f"{value:.2%}" if value is not None else "Not evaluated")
        detail_rows = []
        for name, data in (("Custom CNN", cnn), ("MobileNetV2", mobile)):
            if data:
                macro = data.get("macro_average", {})
                detail_rows.append({"Model": name, "Accuracy": data.get("accuracy"), "Macro precision": macro.get("precision"), "Macro recall": macro.get("recall"), "Macro F1": macro.get("f1_score"), "Test samples": data.get("total_samples", "Unavailable")})
        if detail_rows:
            st.dataframe(pd.DataFrame(detail_rows).set_index("Model"), width="stretch", column_config={key: st.column_config.NumberColumn(key, format="%.2%") for key in ("Accuracy", "Macro precision", "Macro recall", "Macro F1")})
        st.markdown("#### Saved classification curves and confusion matrices")
        for model_name, accuracy, loss, matrix in (
            ("Custom CNN", "custom_cnn_accuracy.png", "custom_cnn_loss.png", "custom_cnn_confusion_matrix.png"),
            ("MobileNetV2", "mobilenet_accuracy.png", "mobilenet_loss.png", "mobilenet_confusion_matrix.png"),
        ):
            curve1, curve2, curve3 = st.columns(3)
            for col, path, caption in zip((curve1, curve2, curve3), (accuracy, loss, matrix), ("Accuracy", "Loss", "Confusion matrix")):
                full = PROJECT_ROOT / "reports/figures" / path
                with col:
                    st.caption(f"{model_name} · {caption}")
                    if full.is_file(): st.image(str(full), width="stretch")
                    else: st.caption("Not available")

with tab_detect:
    st.markdown("#### YOLO26n · held-out test split")
    if not yolo:
        st.info("Object-detection evaluation is not available yet.")
    else:
        st.warning("These saved metrics are provisional: nine of the 224 test images have empty labels, and the 81-label human-review queue has no completed decisions.")
        cols = st.columns(5)
        for col, (label, key) in zip(cols, (("Precision", "precision"), ("Recall", "recall"), ("mAP@50", "map50"), ("mAP@50–95", "map50_95"), ("CPU ms/image", "inference_ms_per_image"))):
            value = yolo.get(key)
            col.metric(label, f"{value:.1%}" if value is not None and key != "inference_ms_per_image" else (f"{value:.1f}" if value is not None else "Not evaluated"))
        class_rows = []
        for name, metrics in yolo.get("per_class", {}).items():
            class_rows.append({"Class": name.title(), **{key: metrics.get(key) for key in ("precision", "recall", "map50", "map50_95")}})
        if class_rows:
            st.markdown("#### Per-class detection results")
            st.dataframe(pd.DataFrame(class_rows).set_index("Class"), width="stretch", column_config={key: st.column_config.NumberColumn(key, format="%.2%") for key in ("precision", "recall", "map50", "map50_95")})
        st.markdown("#### Saved detection evaluation figures")
        image_sets = [
            ("Precision–recall", "reports/yolo/evaluation/BoxPR_curve.png"),
            ("Confusion matrix", "reports/yolo/evaluation/confusion_matrix.png"),
            ("Normalized confusion matrix", "reports/yolo/evaluation/confusion_matrix_normalized.png"),
            ("Training losses", "reports/figures/yolo/training_losses.png"),
            ("Training metrics", "reports/figures/yolo/training_metrics.png"),
        ]
        cols = st.columns(3)
        for index, (caption, relative) in enumerate(image_sets):
            full = PROJECT_ROOT / relative
            with cols[index % 3]:
                st.caption(caption)
                if full.is_file(): st.image(str(full), width="stretch")
                else: st.caption("Not available")

st.caption("Evaluation values are read from the saved JSON reports; this page does not run model evaluation or training.")
