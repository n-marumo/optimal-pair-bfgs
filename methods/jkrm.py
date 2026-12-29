import jax.numpy as jnp

from .common import evaluate, quasi_newton_step, random_update, update_factor


def jkrm(n, L):
    """Jin, Koppel, Rajawat, and Mokhtari (2022), Algorithm 3."""
    def init(problem, x0):
        f, _, g = evaluate(problem, x0)
        return dict(x=x0, f=f, g=g, F=jnp.eye(n) / jnp.sqrt(L))

    def step(problem, state, key):
        x, f, g, F = state["x"], state["f"], state["g"], state["F"]
        Fg = F @ g
        x_new, f_new, cache, ok = quasi_newton_step(problem, x, f, g, -(Fg @ F))
        g_new = problem.gradient(x_new, cache)
        F = update_factor(F, x_new - x, g_new - g, -Fg / jnp.linalg.norm(Fg))
        F = random_update(problem, problem.hessian_data(x_new, cache), F, key)
        return dict(x=x_new, f=f_new, g=g_new, F=F), ok

    return init, step
