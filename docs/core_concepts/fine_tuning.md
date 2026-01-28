# Fine-Tuning

## What is Fine-Tuning?

Fine-Tuning involves **unfreezing part or all of a pre-trained model** and training it further on a new dataset.

This allows the model to:

- Adjust internal representations
- Learn domain-specific patterns
- Achieve higher accuracy

---

## Types of Fine-Tuning

### 1. Full Fine-Tuning

- All layers are trainable
- Maximum flexibility
- High compute and memory cost

---

### 2. Partial Fine-Tuning

- Lower layers are frozen
- Higher layers are trainable
- Common in CNNs and Transformer architectures

---

### 3. Parameter-Efficient Fine-Tuning (PEFT)

- Only small additional parameters are trained
- Base model remains mostly frozen

#### Popular PEFT Techniques

- LoRA
- QLoRA
- Adapters
- Prefix Tuning
- Prompt Tuning

---

## Why Fine-Tuning?

Fine-tuning is useful when:

- You have **moderate to large datasets**
- The target task differs from the source task
- High accuracy is required
- Domain adaptation is needed

---

## Example (Conceptual)

```python
# Unfreeze last few layers
for param in model.encoder.layer[-4:].parameters():
    param.requires_grad = True
```

## Pros and Cons

### Pros

- Higher accuracy
- Task-specific learning
- Better domain adaptation

### Cons

- Risk of overfitting
- Higher computational cost
- Requires careful hyperparameter tuning

| Aspect           | Feature Extraction | Fine-Tuning           |
| ---------------- | ------------------ | --------------------- |
| Trainable Layers | Only head          | Partial or full model |
| Data Requirement | Low                | Medium to High        |
| Compute Cost     | Low                | High                  |
| Flexibility      | Limited            | High                  |
| Overfitting Risk | Low                | Medium to High        |

# Feature Extraction & Fine-Tuning in LLMs

## Feature Extraction in LLMs

Feature extraction in Large Language Models (LLMs) involves using **pre-trained models as frozen embedding generators**.

### Pre-trained Models Used

- BERT
- RoBERTa
- GPT-style models

The extracted embeddings are fed into downstream systems such as classifiers, retrievers, or ranking models.

---

### Common Applications

- Semantic search
- Text clustering
- Retrieval-Augmented Generation (RAG) pipelines

---

## Fine-Tuning in LLMs

Fine-tuning adapts LLMs to specific tasks, domains, or instruction-following behavior by training them on curated datasets.

### Fine-Tuning Approaches

- Instruction tuning
- Domain-specific fine-tuning
- Supervised fine-tuning (SFT)
- Reinforcement Learning with Human Feedback (RLHF)

---

## Efficient LLM Fine-Tuning

To reduce computational and memory costs, **parameter-efficient fine-tuning (PEFT)** techniques are widely used.

### Popular Techniques

- LoRA / QLoRA
- Adapter layers
- Low-rank updates
