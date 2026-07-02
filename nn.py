"""A minimal multi-layer perceptron written in NumPy.

The network is intentionally tiny and dependency-free so that every part of
the knowledge-distillation pipeline (forward pass, gradients, optimizer) is
visible in plain code.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, targets: np.ndarray, eps: float = 1e-12) -> float:
    """Mean cross-entropy between predicted probabilities and (soft) targets."""
    return float(-np.mean(np.sum(targets * np.log(probs + eps), axis=1)))


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Mean KL(p || q) across rows: information lost when q approximates p."""
    return float(np.mean(np.sum(p * (np.log(p + eps) - np.log(q + eps)), axis=1)))


class MLP:
    """Fully connected network with ReLU hidden layers and an Adam optimizer."""

    def __init__(self, layer_sizes: list[int], seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # He initialization keeps ReLU activations well-scaled.
            self.W.append(rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))

        # Adam state.
        self._mW = [np.zeros_like(w) for w in self.W]
        self._vW = [np.zeros_like(w) for w in self.W]
        self._mb = [np.zeros_like(b) for b in self.b]
        self._vb = [np.zeros_like(b) for b in self.b]
        self._t = 0

        self._cache: list[np.ndarray] | None = None

    # ------------------------------------------------------------------ #
    # Forward / backward
    # ------------------------------------------------------------------ #
    def forward(self, X: np.ndarray) -> np.ndarray:
        """Return logits and cache activations for the backward pass."""
        activations = [X]
        h = X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.maximum(z, 0.0) if i < last else z
            activations.append(h)
        self._cache = activations
        return h

    def backward(self, dlogits: np.ndarray):
        """Backpropagate a gradient w.r.t. the output logits."""
        if self._cache is None:
            raise RuntimeError("Call forward() before backward().")
        acts = self._cache
        n_layers = len(self.W)
        gW = [np.empty(0)] * n_layers
        gb = [np.empty(0)] * n_layers
        delta = dlogits
        for i in reversed(range(n_layers)):
            gW[i] = acts[i].T @ delta
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (acts[i] > 0)
        return gW, gb

    def adam_step(self, grads, lr: float = 1e-3, beta1: float = 0.9,
                  beta2: float = 0.999, eps: float = 1e-8) -> None:
        gW, gb = grads
        self._t += 1
        t = self._t
        for i in range(len(self.W)):
            for param, grad, m, v in (
                (self.W[i], gW[i], self._mW, self._vW),
                (self.b[i], gb[i], self._mb, self._vb),
            ):
                m[i] = beta1 * m[i] + (1.0 - beta1) * grad
                v[i] = beta2 * v[i] + (1.0 - beta2) * grad * grad
                m_hat = m[i] / (1.0 - beta1 ** t)
                v_hat = v[i] / (1.0 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # ------------------------------------------------------------------ #
    # Inference helpers
    # ------------------------------------------------------------------ #
    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        h = X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.maximum(z, 0.0) if i < last else z
        return h

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_logits(X).argmax(axis=1)

    def n_params(self) -> int:
        return int(sum(w.size for w in self.W) + sum(b.size for b in self.b))
