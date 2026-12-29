import jax
import jax.numpy as jnp

from .common import evaluate, quasi_newton_step, update_inverse


def rn(n, L):
    """Rodomanov and Nesterov (2021), scheme (4.17)."""
    def init(problem, x0):
        f, _, g = evaluate(problem, x0)
        return dict(x=x0, f=f, g=g, B_inv=jnp.eye(n) / L)

    def step(problem, state, key):
        x, f, g, B_inv = state["x"], state["f"], state["g"], state["B_inv"]
        x_new, f_new, cache, ok = quasi_newton_step(problem, x, f, g, -B_inv @ g)
        s = jax.random.normal(key, (n,))
        s = s / jnp.linalg.norm(s)
        B_inv = update_inverse(B_inv, s, problem.hvp(problem.hessian_data(x_new, cache), s))
        return dict(x=x_new, f=f_new, g=problem.gradient(x_new, cache), B_inv=B_inv), ok

    return init, step
