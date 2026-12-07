# YOLO26n Detection Evaluation

Training completed all 6 configured epochs on CPU using pretrained YOLO26n weights, 320px images, batch 8, and the train/validation splits. The best checkpoint was selected by validation fitness; the held-out test split was evaluated afterward and was not used for selection.

## Test metrics (224 images)

- Precision: **0.8711**
- Recall: **0.7530**
- mAP@50: **0.8216**
- mAP@50–95: **0.5255**
- Inference time: **33.22 ms/image** (Ultralytics CPU validator)
- Best checkpoint size: **5.17 MiB**

| Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Bird | 0.8587 | 0.6102 | 0.7332 | 0.4540 |
| drone | 0.8836 | 0.8958 | 0.9100 | 0.5971 |

Confusion matrix and sample predictions are linked in the project figures directory. The test split has nine empty label files that prior visual inspection flagged as likely containing targets. Metrics are therefore measured but provisional; annotation quality limits interpretation.
