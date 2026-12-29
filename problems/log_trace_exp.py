from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class LogTraceExp(NamedTuple):
    """f(x) = log tr exp(A_0 + sum_i x_i A_i) + gamma/2 |x|^2"""

    A0: jax.Array  # (p, p)
    A: jax.Array  # (p^2, n), columns vec(A_i)
    AT: jax.Array
    f_opt: jax.Array
    gamma: jax.Array

    @property
    def n(self):
        return self.A.shape[1]

    @property
    def L(self):
        A = np.asarray(self.A)
        return float((A * A).sum()) + float(self.gamma)

    @property
    def known_optimal_value(self):
        return float(self.f_opt)

    def objective(self, x):
        p = self.A0.shape[0]
        lam, U = jnp.linalg.eigh(self.A0 + (self.A @ x).reshape(p, p))
        return jax.nn.logsumexp(lam) + 0.5 * self.gamma * (x @ x), (lam, U)

    def gradient(self, x, eig):
        lam, U = eig
        return self.AT @ ((U * jax.nn.softmax(lam)) @ U.T).reshape(-1) + self.gamma * x

    def hessian_data(self, x, eig):
        lam, U = eig
        w = jax.nn.softmax(lam)
        gap = jnp.abs(lam[:, None] - lam[None, :])
        safe_gap = jnp.where(gap > 0.0, gap, 1.0)
        # divided differences of exp
        D = jnp.maximum(w[:, None], w[None, :]) * jnp.where(gap > 0.0, -jnp.expm1(-safe_gap) / safe_gap, 1.0)
        return U, D, w, self.AT @ ((U * w) @ U.T).reshape(-1)

    def hvp(self, hessian_data, v):
        U, D, w, WA = hessian_data
        p = U.shape[0]
        V = U.T @ (self.A @ v).reshape(p, p) @ U
        return self.AT @ (U @ (D * V) @ U.T).reshape(-1) - WA * (w @ jnp.diag(V)) + self.gamma * v

    def hessian(self, hessian_data):
        U, D, w, WA = hessian_data
        p, n = U.shape[0], self.A.shape[1]
        A_eig = jnp.einsum("ca,cdi,db->abi", U, self.A.reshape(p, p, n), U).reshape(p * p, n)
        return A_eig.T @ (D.reshape(-1, 1) * A_eig) - jnp.outer(WA, WA) + self.gamma * jnp.eye(n)


def make_log_trace_exp(n, p, gamma, min_scale, seed=0):
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n + 1, p, p))
    S = 0.5 * (R + R.transpose(0, 2, 1))
    del R
    S[1:] *= np.geomspace(1.0, min_scale, n)[:, None, None]
    lam, U = np.linalg.eigh(S[0])
    w = np.exp(lam - lam.max())
    w /= w.sum()
    W = (U * w) @ U.T
    A = S[1:] - np.einsum("ab,iab->i", W, S[1:])[:, None, None] * np.eye(p)
    f_opt = jax.nn.logsumexp(jnp.linalg.eigh(jnp.asarray(S[0]))[0])
    AT = A.reshape(n, p * p)
    return LogTraceExp(jnp.asarray(S[0]), jnp.asarray(np.ascontiguousarray(AT.T)), jnp.asarray(AT), f_opt,
                       jnp.asarray(gamma))
