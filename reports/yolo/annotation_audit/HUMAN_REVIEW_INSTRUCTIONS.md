# Human Review Instructions — Empty YOLO Labels

## Scope and preservation

This workflow queues the 81 images whose original YOLO labels are empty. The AI screening results are shown only as optional context; they are not human decisions. No review is complete until a human opens each image, checks the corresponding original label, records a decision, and saves it.

The original dataset images and labels are read-only. Do not edit them. The interface writes review decisions to `human_review.csv` and writes boxes only as separate copies beneath `corrected_labels/<split>/`. Train, validation (`valid`), and test copies remain in separate folders. Test annotations are held out and must not be used to tune training.

## Launch

From the project root, activate the project environment and run:

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

Open the **YOLO Annotation Review** page from the sidebar. Select a queue item. The page displays its image at native resolution, provides a full-resolution download for zooming, and shows the paired original YOLO label as read-only text. Review all visible target objects and their extents; do not infer boxes from the AI notes.

## Decisions

- **Confirmed negative**: human confirms no target object; choose Object present `No`, Object class `None`; no boxes are saved.
- **Missing annotation**: human confirms one or more omitted targets; choose `Yes` and Bird, Drone, or Both, enter one box per target, then save. A validated copy is written to `corrected_labels/<split>/<label filename>`.
- **Uncertain**: evidence is insufficient; choose `Uncertain` for presence/class and leave boxes empty. Add a note describing why.
- **Already correctly annotated**: use only if a separate correction copy exists and the reviewer has checked it. This is included for queue/status consistency; it does not alter the original empty label.

Record reviewer notes for ambiguous objects, truncation, occlusion, and any dataset class-policy question. The current queue starts with all human fields at Pending/Uncertain; AI screening values are not copied into those fields.

## YOLO box entry

Enter one row per object in `class_id, x_center, y_center, width, height` order. Class IDs are `0 = Bird`, `1 = Drone`. All four coordinates are normalized to image width/height and must be in [0, 1]. Width and height must be positive, and the box must stay within the image.

For pixel coordinates `(left, top, right, bottom)` on an image of width `W` and height `H`:

- `x_center = ((left + right) / 2) / W`
- `y_center = ((top + bottom) / 2) / H`
- `width = (right - left) / W`
- `height = (bottom - top) / H`

The interface validates values and class consistency before writing. It will not invent or auto-accept annotations.

## Progress and outputs

- `human_review.csv`: editable review queue and saved human decisions.
- `review_progress.md`: counts by split and decision status; refreshed after each save.
- `corrected_labels/<split>/`: only separate human-confirmed label copies.
- `corrected_label_validation.md`: validation of saved copies; before any corrections exist, it reports that there is nothing to validate.

Review is complete only when all 81 items have a final human status and the reviewer has checked the progress and validation reports. The 9 test-split cases should be reviewed separately and kept out of model selection. Do not retrain or revise prior evaluation metrics as part of this preparation phase.
