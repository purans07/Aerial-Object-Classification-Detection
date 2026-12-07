# Custom CNN Training Report

## Configuration

- Device: CPU
- Optimizer: Adam
- Loss: CrossEntropyLoss
- Input: 3×224×224 RGB
- Class mapping: Bird=0, Drone=1
- Batch size: 16
- Learning rate: 0.001
- Maximum epochs: 30
- Early stopping patience: 5

## Results

- Epochs completed: 30
- Highest validation accuracy observed: 0.8416 (84.16%) at epoch 26
- Validation accuracy at lowest-loss checkpoint: 0.8303 (83.03%)
- Best validation loss: 0.394533
- Training duration: 7574.4 seconds (126.24 minutes)
- Trainable parameters: 389,410
- Stopped early: False
- Best checkpoint: `./models/custom_cnn/best_model.pth`
- Final checkpoint: `./models/custom_cnn/final_model.pth`

The test set is evaluated after training from the best-validation checkpoint; its metrics are saved separately in `reports/custom_cnn_evaluation.json`.
