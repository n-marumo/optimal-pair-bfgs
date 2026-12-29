import jax.numpy as jnp

from .common import ARMIJO_GD, backtracking, evaluate


def gd(n):
    def init(problem, x0):
        f, _, g = evaluate(problem, x0)
        return dict(x=x0, f=f, g=g, first_trial=jnp.asarray(1.0))

    def step(problem, state, key):
        g = state["g"]
        x_new, f_new, cache, step_size, ok = backtracking(
            problem, state["x"], state["f"], -g, -(g @ g), state["first_trial"], ARMIJO_GD)
        return dict(x=x_new, f=f_new, g=problem.gradient(x_new, cache), first_trial=2 * step_size), ok

    return init, step
