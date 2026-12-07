# Model Comparison

Both models use the same untouched 215-image test split (Bird=121, Drone=94). The MobileNetV2 values come from the selected epoch-14 validation-loss checkpoint. No test results were used for model selection.

| Measure | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Test accuracy | 85.58% (184/215) | 97.21% (209/215) |
| Macro precision | 85.33% | 97.16% |
| Macro recall | 85.41% | 97.16% |
| Macro F1 | 85.37% | 97.16% |
| Trainable parameters | 389,410 | 2,562 (frozen feature extractor) |
| Total parameters | 389,410 | 2,226,434 |
| Training setup | CPU, batch 16, Adam, 30-epoch cap | CPU, batch 8, Adam, 15-epoch cap |
| Recorded duration | 7,574.4 s (126.24 min; training report) | 3,058.7 s (50.98 min across the initial and resumed runs, including plotting and test evaluation) |

MobileNetV2's reported elapsed time covers two process sessions: five epochs in the initial session, then resume through epoch 15. The timer ran through plotting and test evaluation, so it is an end-to-end elapsed figure rather than a pure training-only timer. The Custom CNN report records training duration. Compare durations with that scope difference in mind. Both runs were CPU-only on this Intel Mac.

## Configuration and artifacts

- Custom CNN: 224×224 RGB inputs, Bird=0 / Drone=1, batch size 16, Adam at 0.001, CrossEntropyLoss, seed 42, ReduceLROnPlateau, 30-epoch maximum.
- MobileNetV2: cached ImageNet weights, 224×224 ImageNet normalization, frozen pretrained feature extractor and two-class head, batch size 8, Adam at 0.001, CrossEntropyLoss, seed 42, ReduceLROnPlateau, early-stopping patience 5, 15-epoch maximum. Augmentation was applied only to training images.
- MobileNetV2 best validation loss: 0.0643 at epoch 14; validation accuracy 99.10%. Training reached the 15-epoch cap.
- Evaluation reports: `custom_cnn_evaluation.json`, `mobilenet_evaluation.json`. Model artifacts are under `models/custom_cnn/` and `models/mobilenet_v2/`.
