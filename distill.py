"""Training loops: standard cross-entropy and soft-target distillation.

The distillation loss follows the classic recipe:

    L = alpha * CE(student, hard labels)
        + (1 - alpha) * T^2 * KL(teacher_soft_T || student_soft_T)

where both distributions are softened with the same temperature T.  The
T^2 factor keeps the soft-target gradient magnitude comparable across
temperatures.  The gradient w.r.t. the student logits works out to:

    alpha * (q - y) + (1 - alpha) * T * (q_T - p_T)

with q the student probabilities, y the one-hot labels, and q_T / p_T the
temperature-softened student / teacher probabilities.
"""

from __future__ import annotations

import numpy as np

from nn import MLP, cross_entropy, kl_divergence, softmax


def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes))
    out[np.arange(len(y)), y] = 1.0
    return out


def accuracy(model: MLP, X: np.ndarray, y: np.ndarray) -> float:
    return float((model.predict(X) == y).mean())


def train(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    teacher_logits: np.ndarray | None = None,
    temperature: float = 4.0,
    alpha: float = 0.3,
    seed: int = 0,
    label: str = "model",
    verbose: bool = True,
) -> dict[str, list[float]]:
    """Train ``model`` and return per-epoch loss / validation accuracy.

    If ``teacher_logits`` is provided the model is trained as a distillation
    student; otherwise it is trained on the hard labels alone.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    n_classes = int(y.max()) + 1
    Y = one_hot(y, n_classes)

    history: dict[str, list[float]] = {"loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        epoch_losses = []
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            Xb, Yb = X[idx], Y[idx]
            m = len(idx)

            logits = model.forward(Xb)
            q = softmax(logits)

            if teacher_logits is None:
                loss = cross_entropy(q, Yb)
                dlogits = (q - Yb) / m
            else:
                tb = teacher_logits[idx]
                p_t = softmax(tb / temperature)
                q_t = softmax(logits / temperature)
                hard = cross_entropy(q, Yb)
                soft = kl_divergence(p_t, q_t)
                loss = alpha * hard + (1.0 - alpha) * temperature ** 2 * soft
                dlogits = (
                    alpha * (q - Yb)
                    + (1.0 - alpha) * temperature * (q_t - p_t)
                ) / m

            grads = model.backward(dlogits)
            model.adam_step(grads, lr=lr)
            epoch_losses.append(loss)

        val_acc = accuracy(model, X_val, y_val)
        history["loss"].append(float(np.mean(epoch_losses)))
        history["val_acc"].append(val_acc)
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(f"  [{label}] epoch {epoch:3d}  "
                  f"loss={history['loss'][-1]:.4f}  val_acc={val_acc:.4f}")

    return history
