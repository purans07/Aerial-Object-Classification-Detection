# YOLO Empty-Annotation Audit

**Audit date:** 2026-12-07
**Dataset:** `object_detection_Dataset/`
**Audit scope:** The 81 YOLO label files that contain no non-whitespace text.

## Audit result

All **81** empty label files were paired with exactly one same-stem image. All **81 images opened and decoded successfully** and measured **416 × 416 pixels**. Split counts:

| Split | Empty labels/images | Likely Drone visually suspected | Uncertain |
|---|---:|---:|---:|
| Train | 66 | 64 | 2 |
| Validation (`valid`) | 6 | 6 | 0 |
| Test | 9 | 9 | 0 |
| **Total** | **81** | **79** | **2** |

A visual sweep of all contact-sheet items was performed. The assessment was made by an AI assistant viewing the images; it is **not a human annotator sign-off**. In 79 images, a drone, multirotor, or drone-equipped frame appears likely to be present. Two related nighttime images (`pic_959...`) remain uncertain because the bright airborne structure is not identifiable with confidence at the provided resolution. No Bird was apparent in the reviewed images.

**No empty annotation is classified as a confirmed negative.** An empty YOLO label can mean either a genuine negative image or an image with missing boxes. The visual assessment supports suspected missing Drone annotations for 79 files, but human review is required before changing ground truth. The two uncertain files also require review. No boxes were invented.

## Test split: nine files requiring priority review

These labels were part of the held-out test split used for existing evaluation. They visually appear to include Drone targets; this is a suspicion, not a verified ground-truth correction.

- `foto01509_png.rf.5f23c36e041f8f98152df63fc6b4e28c.jpg` — `contact_sheets/test_01.png` item 1; Likely present.
- `moto04612_png.rf.78eb17f687d78feace2c92ed8bf05458.jpg` — `contact_sheets/test_01.png` item 2; Likely present.
- `moto05337_png.rf.f9e320767b009d165368fb02906586a3.jpg` — `contact_sheets/test_01.png` item 3; Likely present.
- `moto07425_png.rf.4279164d8375fc2dd36eb7651d0b5aa7.jpg` — `contact_sheets/test_01.png` item 4; Likely present.
- `pic_267_jpg.rf.fbaa366f9a761ab6516a62ca71fd956d.jpg` — `contact_sheets/test_01.png` item 5; Likely present.
- `pic_668_jpg.rf.a79414363fd6701eab68039036323b2d.jpg` — `contact_sheets/test_01.png` item 6; Likely present.
- `pic_700_jpg.rf.115fee3c97bee2654b795beb0791b91b.jpg` — `contact_sheets/test_01.png` item 7; Likely present.
- `pic_814_jpg.rf.d636aa020e05e4b4ef1fe78dbd642d92.jpg` — `contact_sheets/test_01.png` item 8; Likely present.
- `pic_828_jpg.rf.ff8097295de862adbf603b133707e206.jpg` — `contact_sheets/test_01.png` item 9; Likely present.

The associated image/label pairs are in `object_detection_Dataset/test/images/` and `object_detection_Dataset/test/labels/`. Their originals have not been changed.

## Complete contact sheets

Train and validation are paginated to keep images large enough for inspection. `contact_sheet_item` in the CSV maps each image row to its numbered tile.

- `contact_sheets/train_01.png`
- `contact_sheets/train_02.png`
- `contact_sheets/train_03.png`
- `contact_sheets/train_04.png`
- `contact_sheets/train_05.png`
- `contact_sheets/train_06.png`
- `contact_sheets/valid_01.png`
- `contact_sheets/test_01.png`

## CSV fields and interpretation

`empty_annotation_audit.csv` records image and label filenames, split, dimensions, image existence/readability, AI visual-review status, suspected Bird/Drone presence, notes, relative dataset paths, and contact-sheet page/item. Every row says **AI visual review completed; human confirmation pending**; this wording must not be read as a human review.

## Potential effect on existing YOLO test metrics

YOLO evaluation treats an empty label as an image with no ground-truth boxes. If an object is actually present but unannotated, a prediction on that object can be counted as a false positive, lowering measured precision and potentially AP. Since the missed object is absent from the ground-truth set, its missed detection cannot be counted as a normal false negative; recall can therefore be overstated or otherwise unrepresentative. mAP is unreliable because both matching and the positive-instance denominator depend on annotations. If an image is truly negative, an empty label is correct and predictions there should count against precision.

Consequently, the **nine test images make the existing test precision, recall, and mAP provisional** until their labels are human-reviewed. The existing metrics and evaluation files were not changed or recomputed in this audit.

## Recommended next actions

1. Have a human annotator review all 81 full-resolution image/label pairs using the contact sheets and CSV as an index. Decide whether the class definition includes close-ups, parts, controllers, product images, and partially cropped objects.
2. Mark each case in a separate review copy as confirmed negative, missing annotation, or unresolved. For suspected targets, create boxes only through human annotation and verify normalized coordinates.
3. Keep the original dataset immutable. If corrections are approved, create a versioned derived dataset or overlay labels in a separate directory; do not replace these original empty files.
4. Give the nine test cases special handling: preserve the original test set and published metric record. If corrections are authorized, report any corrected-set test results separately and disclose the changed annotations; do not use test outcomes to tune/select a model. If the cases cannot be resolved, state the limitation and do not present the existing test metrics as definitive.
5. Do not retrain or change model/evaluation artifacts as part of this audit.

## Preservation and limitations

This audit was read-only with respect to `object_detection_Dataset/`, trained checkpoints, and existing evaluation reports. The CSV, report, and contact sheets are new files under `reports/yolo/annotation_audit/`. The image review was performed on the extracted 416 × 416 images; semantic edge cases still require a human familiar with the dataset's annotation policy.
## Repository sharing note

Contact sheets contain copies of original dataset images and are excluded from Git. The CSV keeps their relative filenames for the local audit; the source dataset and contact sheets must remain available locally for visual review.
