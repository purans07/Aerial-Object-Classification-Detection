# Dataset Inspection Report

**Project:** Aerial Object Classification & Detection  
**Inspection date:** 2026-12-03  
**Scope:** Read-only inspection of extracted datasets and the supplied project brief. No original dataset files were modified, renamed, deleted, or moved. No model training was started.

## Exact dataset locations

Both datasets are located directly under the project workspace:

- Classification: `./classification_dataset`
- Object detection: `./object_detection_Dataset`

## Folder structures and image counts

### `classification_dataset`

```text
classification_dataset/
├── train/
│   ├── bird/  1,414 images
│   └── drone/ 1,248 images
├── valid/
│   ├── bird/    217 images
│   └── drone/   225 images
└── test/
    ├── bird/    121 images
    └── drone/    94 images
```

| Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Train | 1,414 | 1,248 | 2,662 |
| Validation (`valid`) | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

The counts exactly match the project brief. Bird images exceed drone images overall by 185 (about 11.8% relative to the drone count); this is a modest class imbalance.

### `object_detection_Dataset`

```text
object_detection_Dataset/
├── data.yaml
├── README.dataset.txt
├── README.roboflow.txt
├── train/
│   ├── images/ 2,728 JPG images
│   └── labels/ 2,728 TXT annotations
├── valid/
│   ├── images/   448 JPG images
│   └── labels/   448 TXT annotations
└── test/
    ├── images/   224 JPG images
    └── labels/   224 TXT annotations
```

| Split | Images | Label files | Total |
|---|---:|---:|---:|
| Train | 2,728 | 2,728 | 2,728 images |
| Validation (`valid`) | 448 | 448 | 448 images |
| Test | 224 | 224 | 224 images |
| **Total** | **3,400** | **3,400** | **3,400 images** |

Each image has exactly one label file with the same basename. `data.yaml` declares two classes (`Bird`, `drone`) and train/validation/test image paths. The metadata README also describes this as a YOLOv8 dataset. The project brief specifies detection split sizes of 2,662 / 442 / 215 (3,319 total); the extracted detection dataset instead contains 2,728 / 448 / 224 (3,400 total), so it does **not** match those requested counts. It matches the classification dataset total but this inspection did not determine whether the underlying images are otherwise identical.

## Validation results

- **Classification image decoding:** all 3,319 images were opened and verified successfully; no corrupted or unreadable images found.
- **YOLO image decoding:** all 3,400 JPG images were opened and verified successfully; no corrupted or unreadable images found.
- **Image/label pairing:** no images without a matching `.txt` label and no labels without a matching image were found in any split.
- **YOLO annotation syntax and values:** checked each non-empty row for five fields, integer class ID, numeric coordinates, class IDs within `0..1`, coordinates and sizes in `[0,1]`, positive width/height, and boxes within normalized image bounds. No invalid rows or annotation files were found.
- **Empty labels:** 66 train, 6 validation, and 9 test label files contain no boxes (81 total). Empty YOLO label files can be valid negative examples when the associated image truly contains no target objects. Their contents are structurally valid, but their intended meaning cannot be confirmed without reviewing the images/labels visually.
- **Class counts in YOLO rows:** class ID 0: 3,157 boxes; class ID 1: 1,702 boxes; 4,859 boxes total. According to `data.yaml`, ID 0 is `Bird` and ID 1 is `drone`. These are object/box counts, not counts of distinct images.

## Requirements and training readiness

The project brief calls for binary Bird/Drone classification using train/validation/test folders and optionally YOLOv8 detection using matching image and YOLO text-label folders. The classification directory structure and class counts meet the brief exactly. The detection files use the expected split/image/label layout and valid YOLO-format annotations, but their split totals are larger than the brief's stated counts.

**Configuration note:** `object_detection_Dataset/data.yaml` currently contains `train: ../train/images`, `val: ../valid/images`, and `test: ../test/images`. With the YAML located at the dataset root, those paths resolve one directory above the dataset and appear incorrect for the current tree. They likely need to be `train/images`, `valid/images`, and `test/images` (or equivalent absolute paths) before using this YAML from the dataset root. No configuration was changed during inspection.

**Readiness assessment:**

- **Classification:** structurally ready for training; image integrity and expected class/split counts passed.
- **Object detection:** data content and annotations passed structural validation, but not ready to train directly from the current `data.yaml` until its relative paths are corrected or otherwise verified for the training environment. Also confirm the empty labels are intentional and decide how to handle the difference from the brief's stated detection split sizes.
- **Overall:** classification is ready; detection needs the configuration-path issue resolved. No training was performed.

## Project files considered

The supplied `Project Title (2).docx` describes classification as the core task, with YOLOv8 object detection as optional. It lists classification counts that match exactly and detection counts that differ from the extracted data above.

## Phase 2 follow-up (2026-12-03)

The empty-label images were reviewed together in a contact sheet at thumbnail scale. The images appear to show drones or drone-related objects, so the 81 blank annotations are likely mislabeled negatives rather than reliable no-object examples. This is a visual screening, not a per-box annotation audit; manually correct/review those labels before YOLO training. The files were left untouched.

A corrected config was added at `config/detection.yaml`; its paths resolve to all three verified image folders and the auditor confirms matching label folders, 2 classes, zero unmatched pairs, zero corrupt images, and zero invalid rows. The original `object_detection_Dataset/data.yaml` remains unchanged. Local Ultralytics is not installed, so Ultralytics validation could not be run; the project's independent read-only validator successfully checked the same paths and annotations. Local PyTorch, torchvision, pytest, and PyYAML are also unavailable, so the requested pytest suite could not execute here. Python syntax checks and dependency-independent validation assertions passed. Six figures and the notebook JSON were generated and checked successfully.
