import bz2
import re
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

DATA_DIR = Path(__file__).parent.parent / "data"
DATASETS = {
    "poker": "poker.bz2", "vowel": "vowel.scale", "segment": "segment.scale", "sensit-acoustic": "acoustic_scale.bz2",
    "sensit-seismic": "seismic_scale.bz2", "pendigits": "pendigits", "satimage": "satimage.scale",
    "sensit-combined": "combined_scale.bz2", "connect-4": "connect-4", "covtype": "covtype.scale.bz2",
    "letter": "letter.scale", "sensorless": "Sensorless.scale", "dna": "dna.scale",
}


class LogisticRegression(NamedTuple):
    """f(x) = mean_i log sum_j exp(<a_i, w_j - w_{b_i}>) + gamma/2 |x|^2, x = (w_1, ..., w_K)"""

    A: jax.Array  # (N, d), rows a_i
    AT: jax.Array
    b: jax.Array  # labels 0, ..., K - 1
    b_onehot: jax.Array
    gamma: jax.Array

    known_optimal_value = None

    @property
    def n(self):
        return self.A.shape[1] * self.b_onehot.shape[1]

    @property
    def L(self):
        K = self.b_onehot.shape[1]
        return float(self.gamma) + (1.0 - 1.0 / K) * float(jnp.sum(self.A * self.A)) / self.A.shape[0]

    def _as_matrix(self, x):
        return x.reshape(self.A.shape[1], self.b_onehot.shape[1])

    def objective(self, x):
        scores = self.A @ self._as_matrix(x)
        score_of_label = jnp.take_along_axis(scores, self.b[:, None], axis=1)
        return (jnp.mean(jax.nn.logsumexp(scores - score_of_label, axis=1)) + 0.5 * self.gamma * (x @ x), scores)

    def gradient(self, x, scores):
        return ((self.AT @ (jax.nn.softmax(scores, axis=1) - self.b_onehot)).reshape(-1) / scores.shape[0]
                + self.gamma * x)

    def hessian_data(self, x, scores):
        return jax.nn.softmax(scores, axis=1)

    def hvp(self, probs, v):
        AV = self.A @ self._as_matrix(v)
        R = probs * (AV - jnp.sum(probs * AV, axis=1, keepdims=True))
        return (self.AT @ R).reshape(-1) / probs.shape[0] + self.gamma * v

    def hessian(self, probs):
        N, d, K = self.A.shape[0], self.A.shape[1], probs.shape[1]
        A_probs = (self.A[:, :, None] * probs[:, None, :]).reshape(N, d * K)
        blocks = jax.lax.map(lambda p: (self.AT * p) @ self.A, probs.T)
        k = jnp.arange(K)
        block_diagonal = jnp.zeros((d, K, d, K)).at[:, k, :, k].set(blocks).reshape(d * K, d * K)
        return (block_diagonal - A_probs.T @ A_probs) / N + self.gamma * jnp.eye(d * K)


def load_libsvm(path):
    labels, rows = [], []
    with (bz2.open if path.suffix == ".bz2" else open)(path, "rt") as file:
        for line in file:
            fields = re.sub(r":\s+", ":", line).split()
            if not fields:
                continue
            labels.append(float(fields[0]))
            pairs = [field.split(":") for field in fields[1:]]
            rows.append((np.array([int(index) for index, _ in pairs], dtype=np.int64),
                         np.array([float(value) for _, value in pairs])))
    first_index = 0 if min(r[0].min() for r in rows if r[0].size) == 0 else 1
    X = np.zeros((len(rows), max(r[0].max() for r in rows if r[0].size) + 1 - first_index))
    for i, (indices, values) in enumerate(rows):
        X[i, indices - first_index] = values
    return X, np.array(labels)


def make_logistic(dataset, gamma):
    A, labels = load_libsvm(DATA_DIR / DATASETS[dataset])
    classes, b = np.unique(labels, return_inverse=True)
    norms = np.linalg.norm(A, axis=1)
    A = A / np.where(norms > 0, norms, 1.0)[:, None]
    return LogisticRegression(jnp.asarray(A), jnp.asarray(np.ascontiguousarray(A.T)), jnp.asarray(b),
                              jnp.asarray(np.eye(classes.size)[b]), jnp.asarray(gamma))
