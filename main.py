"""Knowledge distillation from scratch on the scikit-learn digits dataset.

Trains three networks with the NumPy MLP in ``nn.py``:

1. Teacher  - a wide two-hidden-layer network trained on hard labels.
2. Student  - a much smaller network trained on hard labels only (baseline).
3. Student+KD - the same small network trained to match the teacher's
   temperature-softened output distribution in addition to the hard labels.

It then compares test accuracy, parameter count and inference latency, and
saves the training curves to ``distillation_results.png``.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from distill import accuracy, train
from nn import MLP

SEED = 42
TEMPERATURE = 4.0
ALPHA = 0.3  # weight on the hard-label loss; (1 - ALPHA) goes to soft targets
EPOCHS_TEACHER = 40
EPOCHS_STUDENT = 60


def load_data():
    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp
    )
    scaler = StandardScaler().fit(X_train)
    return (
        scaler.transform(X_train), y_train,
        scaler.transform(X_val), y_val,
        scaler.transform(X_test), y_test,
    )


def bench_latency(model: MLP, X: np.ndarray, repeats: int = 200) -> float:
    """Median milliseconds per full-batch forward pass."""
    model.predict(X)  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(X)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main() -> None:
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    n_in = X_train.shape[1]

    print("== 1) Train the teacher (wide MLP, hard labels) ==")
    teacher = MLP([n_in, 256, 128, 10], seed=SEED)
    hist_teacher = train(teacher, X_train, y_train, X_val, y_val,
                         epochs=EPOCHS_TEACHER, lr=1e-3, seed=SEED,
                         label="teacher")

    # Frozen teacher predictions on the training set become the soft targets.
    teacher_logits = teacher.predict_logits(X_train)

    print("== 2) Train the student baseline (small MLP, hard labels only) ==")
    student_plain = MLP([n_in, 16, 10], seed=SEED)
    hist_plain = train(student_plain, X_train, y_train, X_val, y_val,
                       epochs=EPOCHS_STUDENT, lr=1e-3, seed=SEED,
                       label="student")

    print("== 3) Train the distilled student (small MLP, soft + hard) ==")
    student_kd = MLP([n_in, 16, 10], seed=SEED)
    hist_kd = train(student_kd, X_train, y_train, X_val, y_val,
                    epochs=EPOCHS_STUDENT, lr=1e-3, seed=SEED,
                    teacher_logits=teacher_logits,
                    temperature=TEMPERATURE, alpha=ALPHA,
                    label="student+KD")

    # ------------------------------------------------------------------ #
    # Comparison
    # ------------------------------------------------------------------ #
    rows = [
        ("teacher", teacher, hist_teacher),
        ("student (hard labels)", student_plain, hist_plain),
        ("student (distilled)", student_kd, hist_kd),
    ]
    print("\n== Results on the held-out test set ==")
    header = f"{'model':<24}{'params':>9}{'test acc':>10}{'latency (ms)':>14}"
    print(header)
    print("-" * len(header))
    for name, model, _ in rows:
        acc = accuracy(model, X_test, y_test)
        lat = bench_latency(model, X_test)
        print(f"{name:<24}{model.n_params():>9}{acc:>10.4f}{lat:>14.3f}")

    teacher_lat = bench_latency(teacher, X_test)
    kd_lat = bench_latency(student_kd, X_test)
    speedup = (teacher_lat - kd_lat) / teacher_lat * 100.0
    shrink = (1.0 - student_kd.n_params() / teacher.n_params()) * 100.0
    print(f"\nDistilled student is {shrink:.0f}% smaller and "
          f"{speedup:.0f}% faster than the teacher on this benchmark.")

    # ------------------------------------------------------------------ #
    # Plot
    # ------------------------------------------------------------------ #
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, _, hist in rows:
        ax1.plot(hist["loss"], label=name)
        ax2.plot(hist["val_acc"], label=name)
    ax1.set_title("Training loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2.set_title("Validation accuracy")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    for ax in (ax1, ax2):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("distillation_results.png", dpi=150)
    print("Saved training curves to distillation_results.png")


if __name__ == "__main__":
    main()
