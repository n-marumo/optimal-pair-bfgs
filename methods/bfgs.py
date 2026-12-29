import jax.numpy as jnp

from .common import evaluate, quasi_newton_step, update_inverse


def bfgs(n, L):
    def init(problem, x0):
        f, _, g = evaluate(problem, x0)
        return dict(x=x0, f=f, g=g, B_inv=jnp.eye(n) / L)

    def step(problem, state, key):
        x, f, g, B_inv = state["x"], state["f"], state["g"], state["B_inv"]
        x_new, f_new, cache, ok = quasi_newton_step(problem, x, f, g, -B_inv @ g)
        g_new = problem.gradient(x_new, cache)
        return dict(x=x_new, f=f_new, g=g_new, B_inv=update_inverse(B_inv, x_new - x, g_new - g)), ok

    return init, step
