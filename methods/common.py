import jax
import jax.numpy as jnp
from jax import lax

ARMIJO_QN, ARMIJO_GD = 1e-4, 0.5
MIN_STEP_SIZE = 1e-16


def evaluate(problem, x):
    f, cache = problem.objective(x)
    return f, cache, problem.gradient(x, cache)


def decreases(problem, x, f, s, f_new, cache, bound):
    # the second condition implies the first for convex f and is robust to rounding errors
    return lax.cond(f_new <= f + bound, lambda: True, lambda: problem.gradient(x + s, cache) @ s <= bound)


def backtracking(problem, x, f, direction, slope, step_size, armijo):
    def trial(step_size):
        f_new, cache = problem.objective(x + step_size * direction)
        return step_size, f_new, cache, decreases(problem, x, f, step_size * direction, f_new, cache,
                                                  armijo * step_size * slope)

    step_size, f_new, cache, ok = lax.while_loop(
        lambda current: ~current[3] & (0.5 * current[0] >= MIN_STEP_SIZE), lambda current: trial(0.5 * current[0]),
        trial(jnp.asarray(step_size)))
    return x + step_size * direction, f_new, cache, step_size, ok


def quasi_newton_step(problem, x, f, g, direction):
    x_new, f_new, cache, _, ok = backtracking(problem, x, f, direction, g @ direction, 1.0, ARMIJO_QN)
    return x_new, f_new, cache, ok


def update_inverse(B_inv, s, y):
    """BFGS update of B^{-1}."""
    rho, z = 1.0 / (y @ s), B_inv @ y
    return B_inv - rho * (jnp.outer(z, s) + jnp.outer(s, z)) + (rho * rho * (y @ z) + rho) * jnp.outer(s, s)


def update_factor(F, s, y, u):
    """BFGS update of F with F^T F = B^{-1} for s parallel to F^T u (Lin, Ye, and Zhang 2022, Proposition 16)."""
    sy = s @ y
    return F - jnp.outer(F @ y - jnp.sqrt(sy) * u, s) / sy


def random_update(problem, hessian_data, F, key):
    u = jax.random.normal(key, (F.shape[0],))
    u = u / jnp.linalg.norm(u)
    s = u @ F
    return update_factor(F, s, problem.hvp(hessian_data, s), u)
