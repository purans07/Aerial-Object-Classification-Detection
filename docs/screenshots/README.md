# Application Screenshots

## Capture status

The redesigned application pages were inspected in the actual running Streamlit app. The available browser-control interface could display screenshots for visual inspection but did not provide a supported export into project files. **No screenshot image files are included yet.** Do not add mockups or generated substitutes under this directory.

The Settings page currently displays the absolute local project path. A public screenshot of that page must crop or redact that row before it is committed. Do not include private local paths or personal information in a screenshot.

## Manual capture checklist

1. From the project root, activate the virtual environment and run `python -m streamlit run app.py`.
2. Open the printed local URL in Chrome. Use one consistent desktop window/viewport (recommended 1440 × 900 CSS pixels) for the whole gallery.
3. Close developer tools, keep the app in its real state, and do not create a prediction or metric solely for a screenshot. Overview and Model Performance already show saved data; Prediction History should remain empty unless a real inference has been run in that session.
4. Use the macOS screenshot shortcut **Shift–Command–4** to capture the application viewport. Save or move each PNG into this directory using the filenames below.
5. For Settings, crop out or visibly redact the Project directory value before adding the image. The published screenshot must not reveal the user’s home path.
6. Check each image at readable scale and confirm the saved file does not include browser developer tools, private data, an error state, or a fabricated result.
7. Add the relative image links to the README’s Application Preview section only after each corresponding image exists.

## Recommended files

| Page | Suggested screenshot |
|---|---|
| Overview | `overview.png` |
| Classification | `classification.png` |
| Object Detection | `object_detection.png` |
| Annotation Review | `annotation_review.png` |
| Dataset Explorer | `dataset_explorer.png` |
| Model Performance | `model_performance.png` |
| Prediction History | `prediction_history.png` |
| Reports | `reports.png` |
| Settings | `settings.png` |

Capture the actual current state. An empty uploader or an empty prediction-history state is acceptable when it accurately reflects the running session. Do not mark a screenshot complete until its image file is present in this folder.
