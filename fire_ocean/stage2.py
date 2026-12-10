"""Stage 2: steps toward general learning ability (not AGI).

Three measurable capabilities added on top of the Stage 1 prototype:

1. Online continual learning -- a recursive-least-squares (RLS) readout
   that learns from a stream of triples one at a time, with an optional
   forgetting factor for distribution shift.
2. Concept formation -- k-means (NumPy only) over reservoir context
   states; clusters become unnamed concept nodes in the relation graph.
3. Curiosity-driven active observation -- candidate queries are scored
   by readout uncertainty (top-2 margin) and observed in that order,
   compared against a random baseline under a limited budget.

Everything here is measured on the same synthetic relational dataset as
Stage 1, whose latent group structure is supplied by the experimenter.
These are controlled tests of learning mechanisms, not evidence of
general intelligence.  Negative results are reported in the README.
"""

from __future__ import annotations

import numpy as np


class RLSReadout:
    """Online ridge readout via recursive least squares.

    ``forgetting`` (lambda) < 1 exponentially down-weights old samples,
    which helps after a distribution shift and hurts stability if set
    too low (measured in the README).  With lambda = 1 and one pass it
    matches batch ridge with the same ``alpha``.
    """

    def __init__(self, n_features: int, n_outputs: int,
                 alpha: float = 0.1, forgetting: float = 1.0) -> None:
        if not 0.0 < forgetting <= 1.0:
            raise ValueError("forgetting must be in (0, 1]")
        self.alpha = float(alpha)
        self.forgetting = float(forgetting)
        d = int(n_features) + 1  # + bias
        self.P = np.eye(d) / self.alpha
        self.w = np.zeros((d, int(n_outputs)))
        self.n_updates = 0

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.hstack([X, np.ones((len(X), 1))]) @ self.w

    def update(self, x: np.ndarray, target_index: int) -> None:
        xb = np.append(np.asarray(x, dtype=float), 1.0)
        Px = self.P @ xb
        gain = Px / (self.forgetting + xb @ Px)
        target = np.zeros(self.w.shape[1])
        target[int(target_index)] = 1.0
        self.w += np.outer(gain, target - xb @ self.w)
        self.P = (self.P - np.outer(gain, Px)) / self.forgetting
        self.n_updates += 1


def kmeans(X: np.ndarray, k: int, seed: int = 0, n_init: int = 8,
           max_iter: int = 100):
    """Plain k-means with k-means++ seeding; best of ``n_init`` restarts.

    Returns (labels, centers, inertia).  NumPy only, no sklearn.
    """
    X = np.asarray(X, dtype=float)
    if not 1 <= k <= len(X):
        raise ValueError("k must be between 1 and len(X)")
    best = None
    for restart in range(n_init):
        rng = np.random.default_rng(seed + restart)
        centers = [X[int(rng.integers(len(X)))]]
        for _ in range(k - 1):
            d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2)
                        .sum(axis=-1), axis=1)
            total = d2.sum()
            if total <= 0:
                centers.append(X[int(rng.integers(len(X)))])
            else:
                centers.append(X[int(rng.choice(len(X), p=d2 / total))])
        centers = np.array(centers)
        labels = np.zeros(len(X), dtype=int)
        for _ in range(max_iter):
            labels = np.argmin(
                ((X[:, None, :] - centers[None]) ** 2).sum(axis=-1), axis=1)
            new = np.array([
                X[labels == j].mean(axis=0) if np.any(labels == j)
                else centers[j] for j in range(k)])
            if np.allclose(new, centers):
                centers = new
                break
            centers = new
        inertia = float(((X - centers[labels]) ** 2).sum())
        if best is None or inertia < best[2]:
            best = (labels, centers, inertia)
    return best


def purity_score(true_labels, pred_labels) -> float:
    """Cluster purity: fraction in each cluster's majority true class."""
    true = np.asarray(true_labels)
    pred = np.asarray(pred_labels)
    if len(true) != len(pred) or len(true) == 0:
        raise ValueError("label arrays must be non-empty and equal length")
    correct = 0
    for cluster in np.unique(pred):
        members = true[pred == cluster]
        _, counts = np.unique(members, return_counts=True)
        correct += int(counts.max())
    return correct / len(true)


def uncertainty_margin(scores: np.ndarray) -> np.ndarray:
    """Curiosity score: negative top-2 margin (higher = more uncertain)."""
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    ordered = np.sort(scores, axis=1)
    return -(ordered[:, -1] - ordered[:, -2])


def uncertainty_entropy(scores: np.ndarray,
                        temperature: float = 1.0) -> np.ndarray:
    """Curiosity score: entropy of softmax(scores / temperature)."""
    scores = np.atleast_2d(np.asarray(scores, dtype=float)) / temperature
    scores = scores - scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(np.maximum(probs, 1e-12))).sum(axis=1)
