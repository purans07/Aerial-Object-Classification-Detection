# AerialVision AI — Streamlit Cloud Preparation Report

**Date:** 2026-12-09
**Repository:** `purans07/Aerial-Object-Classification-Detection`
**Entrypoint:** `app.py`
**Deployment status:** **Prepared for review; not deployed.** Public demo mode, a production dependency manifest, and Linux/Python 3.12 smoke verification are complete. Actual Streamlit Community Cloud deployment and hosted browser verification have not been performed.

No original datasets, annotations, model checkpoints, training histories, or evaluation results were modified. No model training or Streamlit Cloud deployment was performed.

## Changes implemented

- Added `src/app_mode.py` to select `local` or `public_demo` mode. `AERIALVISION_MODE` is read from the process environment first, then from Streamlit secrets. With no setting, the mode defaults to `local` to preserve the existing local experience. Unknown mode values fail at startup instead of silently selecting a mode.
- Updated `app.py` to build navigation from the selected mode. Local mode retains all nine pages, including Annotation Review. Public demo mode omits Annotation Review and displays a sidebar note that human review is local-only.
- Updated Overview to identify public demo mode, explain that uploads are processed on the hosted server, warn when dataset files are absent, and avoid presenting the review workflow as an online action. Existing metric values still come from the saved evaluation reports; the YOLO provisional caveat remains visible.
- Updated Dataset Explorer to show a clear unavailable-data message when dataset directories contain no images. It hides absolute checkout paths in public mode. Local mode retains the existing path details and dataset functionality.
- Updated classification and detection pages to import inference dependencies only when a user submits an image. Missing checkpoints and import/runtime failures now produce clear messages; public errors avoid printing server paths. Upload errors remain distinct from checkpoint errors.
- Updated Settings to hide the absolute project directory in public mode and clarify remote-server processing. Local mode retains the existing directory display.
- Updated the YOLO loader to use temporary directories for Ultralytics and Matplotlib caches before importing Ultralytics. Uploaded inference remains in memory; no upload files are written by these changes. Existing CPU-only model loading and `st.cache_resource` model caching are retained.
- Reworked root `requirements.txt` into the production dependency manifest. It pins the versions already installed in the verified local environment and selects `torch==2.2.2+cpu` / `torchvision==0.17.2+cpu` for Linux x86_64 through the PyTorch CPU wheel index. It does not select CUDA PyTorch wheels.
- Added root `packages.txt` with Debian `libgl1` and `libglib2.0-0`, required by the `opencv-python` Linux wheel. A clean slim Linux image initially failed to import `cv2` without `libGL.so.1`; the declared packages resolved that failure.
- Added `requirements-dev.txt` for pytest and JupyterLab, keeping those tools out of Community Cloud’s root production dependency file.
- Added mode/navigation/error tests and a public-mode AppTest.

## Verification results

### Local macOS verification

The project virtual environment is Python 3.12.11 on macOS x86_64. The pinned versions match the installed local packages, including Streamlit 1.60.0, PyTorch 2.2.2, TorchVision 0.17.2, Ultralytics 8.4.226, and OpenCV 4.11.0.86.

- Full project suite: **54 passed**, with 2 third-party protobuf deprecation warnings.
- Python compilation: passed for `app.py`, `src/`, `pages/`, and `tests/`.
- `git diff --check`: passed.
- Existing AppTest navigation test still renders all nine local routes, including Annotation Review.
- Public-mode AppTest: Overview rendered with the public banner and no exceptions.
- Isolated no-data/no-checkpoint demo smoke test: a temporary checkout without either original dataset or model checkpoints rendered Overview, Dataset Explorer, Classification, and Object Detection pages without exceptions. Missing dataset messages appeared; models were not loaded because no image was submitted. Temporary test checkout was removed.
- Existing full-suite inference tests load the local MobileNetV2 and YOLO checkpoints and exercise real-image inference. This verifies the existing local model behavior, not Linux Cloud loading.
- The local application remains in default `local` mode because no mode environment variable or local secrets value is configured.
- The original dataset folders, annotation CSVs, corrected-label area, checkpoints, training histories, and evaluation artifacts are unchanged.

### Public demo behavior

- **Local mode:** all nine routes remain present. Local Annotation Review continues using the existing CSV and split-specific corrected-label workflow.
- **Public demo mode:** the Annotation Review route and Overview quick action are hidden. A sidebar/Overview message says annotation review is available only in the local app.
- **Missing datasets:** Overview and Dataset Explorer report unavailable data; counts resolve to zero and the app does not need the source dataset to render.
- **Missing checkpoints:** checkpoint loaders do not download or substitute weights. Missing model files produce a checkpoint-unavailable message; dependency/load errors are shown without exposing server paths in public mode.
- **Metrics:** Overview and Model Performance continue to display only saved report values. No predictions or metrics are fabricated by the mode switch.
- **Local behavior:** mode defaults to `local`; the existing dataset, model, report, and file-based review pages remain in the navigation.

### Linux compatibility

**Verified in an isolated Linux container (Debian Bookworm, Python 3.12.16, x86_64).** Root `requirements.txt` installed successfully, and imports succeeded for Streamlit 1.60.0, `torch 2.2.2+cpu`, TorchVision 0.17.2+cpu, Ultralytics 8.4.226, and OpenCV 4.11.0.86. `torch.cuda.is_available()` was false. The test installed the declared `libgl1` and `libglib2.0-0` system libraries and mounted a temporary application snapshot read-only without original datasets. The public Overview and Dataset Explorer rendered without exceptions; MobileNetV2 and YOLO26n checkpoints both loaded and ran CPU inference on a synthetic image. Both model objects remained loaded in the same process during the smoke test under a 2.7 GB container memory cap; peak memory was not recorded. Streamlit Community Cloud’s exact Debian base, Cloud resource behavior, and hosted request path have not been tested.

## Runtime and data safety notes

- Project-root paths are derived from the repository location. No Mac Desktop absolute path is required by the app.
- The original datasets remain excluded from Git. Dataset Explorer can explain their absence; human case review cannot proceed without the images and labels.
- Public mode removes the file-writing Annotation Review route, avoiding Cloud-local CSV/correction writes in a public demo.
- Classification uses CPU and the checkpoint is cached once by Streamlit. YOLO prediction explicitly uses `device='cpu'` and is cached once. Both caches coexisted successfully in the Linux smoke test under a 2.7 GB cap; peak memory and Community Cloud latency are still unmeasured.
- Ultralytics’ dependency metadata installs `nvidia-ml-py` for GPU discovery, but the selected Torch/TorchVision wheels are CPU-only and no CUDA runtime was installed.
- Uploads are decoded in memory; there is no new upload temp-file persistence. The public UI says images go to the hosted application server.
- The included inference checkpoints are the existing tracked small checkpoints; no training/recovery checkpoint was added or removed.

## Remaining deployment blockers

1. Before creating a public Cloud app, set `AERIALVISION_MODE = "public_demo"` in that app’s Streamlit Cloud Secrets. Without the explicit setting, the app intentionally defaults to the full local mode for developer compatibility.
2. The hosted demo will not have Dataset Explorer samples or human-review images because the original data is not in the repository. Do not upload original datasets to make those pages work.
3. Streamlit Community Cloud’s exact build and hosted browser workflow have not been tested. Run a hosted smoke test and confirm memory, cold-start, and inference latency before sharing the URL.

## Exact deployment instructions (after approval)

1. Confirm the approved deployment-preparation commit is present on the GitHub `main` branch.
2. Connect the repository in Streamlit Community Cloud and select:
   - Repository: `purans07/Aerial-Object-Classification-Detection`
   - Branch: `main`
   - Main file path: `app.py`
   - Python version: **3.12** in Advanced settings.
3. In the app’s Cloud Secrets UI, add:
   ```toml
   AERIALVISION_MODE = "public_demo"
   ```
   This is a mode setting, not an API credential. Do not create or commit a local secrets file.
4. Deploy after reviewing the verified Linux results. Confirm the sidebar omits Annotation Review and states that review is local-only.
5. Smoke-test Overview, dataset-unavailable notices, classification upload, YOLO upload, annotated PNG download, Model Performance, Reports, and session history. Confirm no training or original dataset is present in the deployment.
6. Review Cloud logs and memory behavior, then share the app only after those checks succeed.

Streamlit references: [Community Cloud dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization), [Python version selection](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python), and [app resources](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).
