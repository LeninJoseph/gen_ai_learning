# Feature Extraction and Fine-Tuning

## Overview

Feature Extraction and Fine-Tuning are two fundamental strategies in **Transfer Learning**.  
They enable reuse of pre-trained models to solve new tasks efficiently, reducing training time, data requirements, and computational cost.

These techniques are widely used in:

- Computer Vision
- Natural Language Processing
- Speech Recognition
- Large Language Models (LLMs)

---

## Feature Extraction

### What is Feature Extraction?

Feature Extraction uses a **pre-trained model as a fixed feature generator**.  
The learned representations are reused, and **only a new task-specific head** is trained.

The core idea:

> “Do not change what the model already knows; only learn how to use it.”

---

### How Feature Extraction Works

1. Load a pre-trained model
2. Freeze all base (backbone) layers
3. Remove the original output layer
4. Add a new task-specific head
5. Train only the newly added layers

---

### Why Use Feature Extraction?

Feature extraction is ideal when:

- The dataset is **small**
- The new task is **similar** to the original task
- Compute resources are limited

---

### Common Use Cases

- Image classification using CNN backbones (ResNet, VGG)
- Text classification using embeddings from BERT
- Sentiment analysis
- Speech and audio classification
- Recommendation systems

---

### Example (Conceptual)

```python
# Freeze backbone layers
for param in model.backbone.parameters():
    param.requires_grad = False
```

### Pros and Cons

#### Pros

- Fast training
- Low computational cost
- Less risk of overfitting
- Stable and predictable behavior

#### Cons

- Limited adaptability
- Cannot deeply learn task-specific patterns
