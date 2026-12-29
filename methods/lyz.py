import jax.numpy as jnp

from .common import evaluate, quasi_newton_step, random_update


def lyz(n, L):
    """Lin, Ye, and Zhang (2022), Algorithm 7."""
    def init(problem, x0):
        f, _, g = evaluate(problem, x0)
        return dict(x=x0, f=f, g=g, F=jnp.eye(n) / jnp.sqrt(L))

    def step(problem, state, key):
        x, f, g, F = state["x"], state["f"], state["g"], state["F"]
        x_new, f_new, cache, ok = quasi_newton_step(problem, x, f, g, -((F @ g) @ F))
        F = random_update(problem, problem.hessian_data(x_new, cache), F, key)
        return dict(x=x_new, f=f_new, g=problem.gradient(x_new, cache), F=F), ok

    return init, step
