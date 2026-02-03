# Model Evaluation Report

## SAR Flood Detection Model Performance

This document provides a comprehensive evaluation of the trained ResNet-18 model for binary flood detection using Sentinel-1 SAR imagery.

---

## Executive Summary

| Metric        | Best Value        | Final Epoch (50) |
| ------------- | ----------------- | ---------------- |
| **Accuracy**  | 74.59% (Epoch 39) | 67.21%           |
| **Precision** | 78.97% (Epoch 15) | 67.67%           |
| **Recall**    | 74.59% (Epoch 39) | 67.21%           |
| **F1 Score**  | 70.26% (Epoch 39) | 67.42%           |

---

## Detailed Metrics Analysis

### 1. Accuracy

**Definition**: The proportion of correctly classified samples out of all samples.

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

| Split                       | Value                 |
| --------------------------- | --------------------- |
| Training Accuracy (Final)   | **83.08%**            |
| Validation Accuracy (Final) | **67.21%**            |
| Best Validation Accuracy    | **74.59%** (Epoch 39) |

**Interpretation**: The model achieves reasonable accuracy on the validation set, with the training accuracy being notably higher, indicating some degree of overfitting.

---

### 2. Precision

**Definition**: The proportion of true positive predictions among all positive predictions. High precision means fewer false alarms.

$$\text{Precision} = \frac{TP}{TP + FP}$$

| Metric                     | Value                 |
| -------------------------- | --------------------- |
| Final Validation Precision | **67.67%**            |
| Best Validation Precision  | **78.97%** (Epoch 15) |

**Interpretation**: The model correctly identifies about 68% of its positive predictions as actual floods, minimizing false positive flood alerts.

---

### 3. Recall (Sensitivity)

**Definition**: The proportion of actual positive cases that were correctly identified. High recall means fewer missed flood events.

$$\text{Recall} = \frac{TP}{TP + FN}$$

| Metric                  | Value                 |
| ----------------------- | --------------------- |
| Final Validation Recall | **67.21%**            |
| Best Validation Recall  | **74.59%** (Epoch 39) |

**Interpretation**: The model successfully detects approximately 67% of actual flood events. For flood detection, recall is critical as missing a flood event (false negative) can have severe consequences.

---

### 4. F1 Score

**Definition**: The harmonic mean of precision and recall, providing a balanced measure of model performance.

$$\text{F1 Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

| Metric                    | Value                 |
| ------------------------- | --------------------- |
| Final Validation F1 Score | **67.42%**            |
| Best Validation F1 Score  | **70.26%** (Epoch 39) |

**Interpretation**: The F1 score demonstrates balanced performance between precision and recall, indicating the model maintains reasonable trade-off between avoiding false alarms and detecting actual floods.

---

## Training Progress Summary

### Loss Curves

| Epoch | Train Loss | Validation Loss |
| ----- | ---------- | --------------- |
| 1     | 0.7280     | 0.6725          |
| 10    | 0.6919     | 0.6519          |
| 20    | 0.6625     | 0.6696          |
| 30    | 0.5694     | 0.8521          |
| 40    | 0.4515     | 0.6573          |
| 50    | 0.4039     | 0.6514          |

### Accuracy Progression

| Epoch | Train Accuracy | Validation Accuracy |
| ----- | -------------- | ------------------- |
| 1     | 53.71%         | 62.30%              |
| 10    | 56.22%         | 65.57%              |
| 20    | 65.31%         | 64.75%              |
| 30    | 70.07%         | 44.26%              |
| 40    | 78.04%         | 69.67%              |
| 50    | 83.08%         | 67.21%              |

---

## Best Model Checkpoint

The best model was saved based on **highest validation F1 score**.

| Checkpoint              | F1 Score   | Epoch |
| ----------------------- | ---------- | ----- |
| `checkpoint_best.pth`   | **70.26%** | 39    |
| `checkpoint_latest.pth` | 67.42%     | 50    |

---

## Performance Observations

### Strengths

1. **Stable Training**: Loss consistently decreased during training
2. **Class Imbalance Handling**: Weighted cross-entropy helped address the ~70:30 class distribution
3. **Reasonable Generalization**: Model shows ability to generalize to unseen validation data

### Areas for Improvement

1. **Validation Variance**: Validation metrics show significant fluctuation across epochs
2. **Overfitting**: Gap between training (~83%) and validation (~67%) accuracy suggests overfitting
3. **Recall Enhancement**: For flood detection, higher recall would be preferred to minimize missed events

---

## Recommendations

1. **Model Selection**: Use `checkpoint_best.pth` for inference (Epoch 39, F1=70.26%)
2. **Consider Early Stopping**: Best performance achieved at epoch 39, not final epoch
3. **Data Augmentation**: More aggressive augmentation may help reduce overfitting
4. **Threshold Tuning**: Adjust classification threshold to optimize recall for flood detection use case

---

## Configuration Summary

| Parameter     | Value                       |
| ------------- | --------------------------- |
| Model         | ResNet-18 (2-channel input) |
| Optimizer     | Adam                        |
| Learning Rate | 1e-4                        |
| Scheduler     | Cosine Annealing            |
| Batch Size    | 16                          |
| Epochs        | 50                          |
| Loss Function | Weighted Cross-Entropy      |

---

## Files Reference

- **Model Checkpoints**: `checkpoints/checkpoint_best.pth`, `checkpoints/checkpoint_latest.pth`
- **Training History**: `checkpoints/training_history.json`
- **Training Curves**: `checkpoints/training_curves.png`
- **Configuration**: `checkpoints/config.json`

---

_Report generated based on training history from 50 epochs of model training._
