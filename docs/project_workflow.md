# Project Workflow and Phase Status

This is a Labmentix internship project. Status below follows the saved code, reports, and review CSVs. “Prepared” does not mean human review is complete.

| Phase | Work | Current status |
|---|---|---|
| 1 | Dataset inspection | Complete; inspection report saved. Original datasets remain local. |
| 2 | Preprocessing, data loading, visualizations, and YOLO configuration | Complete; modules, config, notebook, and figures exist. |
| 3 | Custom CNN development and classification evaluation | Complete; 30-epoch run and held-out results are saved. |
| 4 | MobileNetV2 transfer learning and evaluation | Complete; resumed from checkpoint and finished 15 epochs; test report saved. |
| 5 | YOLO26n training and evaluation | Training/evaluation complete; metrics remain provisional due to 81 empty labels, including 9 in test. |
| 6 | Streamlit application | Implemented with nine pages and CPU model integrations. The browser's native file selection/download path still needs manual end-to-end verification. |
| 7 | Empty-annotation audit | Audit records and contact sheets were generated locally; AI screening is not human annotation approval. |
| 8 | Human-review workflow | Prepared. The current CSV has 0 reviewed and 81 pending; no confirmed corrections exist. |
| 9 | Future phase | Not started. |

## Reproducible project sequence

1. Inspect the extracted dataset structure and keep existing train/validation/test splits.
2. Create the Python 3.12 project environment and install `requirements.txt`.
3. Verify local dataset paths and annotations; do not edit source images/labels during validation.
4. Run preprocessing and inspect saved exploratory figures.
5. Train/evaluate the Custom CNN and MobileNetV2 using only the original training/validation splits for fitting and selection.
6. Train the YOLO detector using the configured train/validation sets; evaluate on the test split only after selection.
7. Review empty YOLO label files with human decisions. Keep corrections separate and preserve split separation.
8. Run the Streamlit application with saved checkpoints and local report files.
9. Run tests and document actual results and limitations.

## Important evaluation rule

The YOLO test metrics are provisional because nine test images have empty labels that may omit objects. Human review must not use the existing test metrics to adjust the model. If ground truth is corrected, define a clean evaluation protocol and preserve the old report for provenance rather than overwriting it silently.
