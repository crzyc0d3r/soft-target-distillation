# soft-target-distillation

Knowledge distillation implemented from scratch in NumPy, on CPU, in under a
minute of runtime.

## What this does and why

Accuracy is rarely the only thing that decides which model ships. Inference
latency, memory footprint, and scalability matter just as much in production.
Knowledge distillation is one of the standard compression techniques: you
train a large **teacher** model normally, then train a small **student**
model to mimic the teacher's *output distribution* rather than only the hard
labels. The softened probabilities (controlled by a temperature `T`) carry
"dark knowledge" about how classes relate — information a one-hot label
throws away. DistilBERT is the famous real-world example: roughly 40% smaller
than BERT while keeping about 97% of its capability.

This repo demonstrates the full recipe on the scikit-learn digits dataset
with a hand-rolled NumPy MLP, so every gradient is visible:

1. Train a wide teacher MLP (two hidden layers) on hard labels.
2. Train a small student MLP (one tiny hidden layer) on hard labels — the
   baseline.
3. Train an identical student with the distillation loss
   `alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(teacher_T || student_T)`.
4. Compare test accuracy, parameter counts, and inference latency, and plot
   the training curves.

The distilled student typically closes part of the gap to the teacher while
being an order of magnitude smaller and measurably faster.

## Code map

| File | Responsibility |
| --- | --- |
| `nn.py` | Minimal NumPy MLP: He init, ReLU, softmax, cross-entropy, KL divergence, manual backprop, Adam optimizer, parameter counting. |
| `distill.py` | Training loop shared by all three models; implements the hard-label loss and the temperature-scaled soft-target (KD) loss and its gradient. |
| `main.py` | Orchestrates the experiment: loads/splits digits, trains teacher → student → distilled student, benchmarks latency, prints the comparison table, saves `distillation_results.png`. |
| `requirements.txt` | numpy, scikit-learn, matplotlib. |

## Architecture / data flow

```mermaid
flowchart LR
    D[digits dataset] -->|train split| T[Teacher MLP 64-256-128-10]
    T -->|frozen logits / T| S2[Student MLP 64-16-10 + KD loss]
    D -->|hard labels| S1[Student MLP 64-16-10 baseline]
    D -->|hard labels| S2
    D -->|hard labels| T
    T --> E[Evaluation: accuracy, params, latency]
    S1 --> E
    S2 --> E
    E --> P[distillation_results.png + console table]
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Everything runs on CPU in well under a minute. Tune `TEMPERATURE`, `ALPHA`,
and the layer sizes at the top of `main.py` to see how they change the
student's ability to absorb the teacher's knowledge.

## Notes

- One known limitation of distillation, reproduced here: you still have to
  train the large teacher first, which may not be feasible in tightly
  resource-constrained environments.
- The `T^2` factor in the loss keeps soft-target gradients comparable in
  magnitude as you raise the temperature (see Hinton et al., *Distilling the
  Knowledge in a Neural Network*, 2015: https://arxiv.org/abs/1503.02531).
