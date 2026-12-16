# Knowledge distillation with soft targets

Compare a teacher network with two smaller students on the scikit-learn
digits dataset. One student trains on class labels alone. The other also
learns from the teacher's class probabilities. All three train on the CPU
using NumPy.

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
3. Train an identical student with the combined distillation loss below.
4. Compare test accuracy, parameter counts, and inference latency, and plot
   the training curves.

Let $`p_T`$ and $`q_T`$ denote teacher and student probabilities at
temperature $`T`$, and let $`q_1`$ denote ordinary student probabilities.
The hard-label loss has weight $`\alpha`$.

```math
L=\alpha\,\mathrm{CE}(y,q_1)+(1-\alpha)T^2\,D_{\mathrm{KL}}(p_T\parallel q_T)
```

Compare the two students to isolate the effect of soft targets. Their
architecture is the same, so differences in accuracy do not come from
adding parameters.

## Code map

| File | Responsibility |
| --- | --- |
| `nn.py` | Minimal NumPy MLP: He init, ReLU, softmax, cross-entropy, KL divergence, manual backprop, Adam optimizer, parameter counting. |
| `distill.py` | Training loop shared by all three models; implements the hard-label loss and the temperature-scaled soft-target (KD) loss and its gradient. |
| `main.py` | Orchestrates the experiment: loads/splits digits, trains teacher → student → distilled student, benchmarks latency, prints the comparison table, saves `distillation_results.png`. |
| `requirements.txt` | numpy, scikit-learn, matplotlib. |

## Architecture / data flow

![Knowledge distillation with soft targets workflow from digits dataset to distillation_results.png + console table](docs/architecture.svg)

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
- The $`T^2`$ factor in the loss keeps soft-target gradients comparable in
  magnitude as you raise the temperature (see Hinton et al., *Distilling the
  Knowledge in a Neural Network*, 2015: https://arxiv.org/abs/1503.02531).
