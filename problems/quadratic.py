from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Quadratic(NamedTuple):
    """f(x) = <x, A x> / 2"""

    A: jax.Array

    known_optimal_value = 0.0

    @property
    def n(self):
        return self.A.shape[0]

    @property
    def L(self):
        return float(np.trace(np.asarray(self.A)))

    def objective(self, x):
        Ax = self.A @ x
        return 0.5 * (x @ Ax), Ax

    def gradient(self, x, Ax):
        return Ax

    def hessian_data(self, x, Ax):
        return jnp.zeros(())

    def hvp(self, hessian_data, v):
        return self.A @ v

    def hessian(self, hessian_data):
        return self.A


def make_quadratic(n, condition_number, seed=0):
    rng = np.random.default_rng(seed)
    eigenvalues = np.geomspace(1.0, 1.0 / condition_number, n)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Quadratic(jnp.asarray((Q * eigenvalues) @ Q.T))
