import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .common import ARMIJO_GD, backtracking, decreases, evaluate, update_factor

MACHINE_EPS = np.finfo(np.float64).eps


def gd_step(problem, x, f, g, gGg):
    gg = g @ g
    x_new, f_new, cache, _, ok = backtracking(problem, x, f, -g, -gg, gg / gGg, ARMIJO_GD)
    return x_new, f_new, cache, ok


def lanczos_eigenpairs(problem, hessian_data, F, key, m):
    """Algorithm 2 with full reorthogonalization and restarts."""
    n = F.shape[0]
    P, Q, GQ = (jnp.zeros((m, n)) for _ in range(3))
    alpha, beta = jnp.zeros(m), jnp.zeros(m)
    u = jax.random.normal(key, (n,))
    p, p_prev, beta_i, unused_row = u / jnp.linalg.norm(u), jnp.zeros(n), jnp.asarray(0.0), jnp.asarray(1)
    for i in range(m):
        q = p @ F
        Gq = problem.hvp(hessian_data, q)
        alpha_i = q @ Gq
        P, Q, GQ, alpha = P.at[i].set(p), Q.at[i].set(q), GQ.at[i].set(Gq), alpha.at[i].set(alpha_i)
        if i == m - 1:
            break
        r = F @ Gq - alpha_i * p - beta_i * p_prev
        for _ in range(2):
            r = r - (P @ r) @ P
        rr = r @ r
        T_norm = jnp.max(alpha + beta + jnp.append(beta[1:], 0.0))
        restart = rr <= MACHINE_EPS * T_norm * T_norm

        def restart_vector():
            z = jax.random.normal(key, (m, n))[unused_row]
            for _ in range(2):
                z = z - (P @ z) @ P
            return z / jnp.linalg.norm(z)

        p_prev = jnp.where(restart, 0.0, p)
        beta_i = jnp.where(restart, 0.0, jnp.sqrt(rr))
        p = lax.cond(restart, restart_vector, lambda: r / jnp.sqrt(rr))
        beta, unused_row = beta.at[i + 1].set(beta_i), unused_row + restart
    T = jnp.diag(alpha) + jnp.diag(beta[1:], 1) + jnp.diag(beta[1:], -1)
    # (eigenvalue, v, G v, u) with v = F^T u for the smallest and the largest eigenvalues
    theta, Z = jnp.linalg.eigh(T)
    return tuple((theta[j], Z[:, j] @ Q, Z[:, j] @ GQ, Z[:, j] @ P) for j in (0, -1))


def exact_eigenpairs(G, F):
    """Exact eigenpairs by a dense eigendecomposition."""
    lam, U = jnp.linalg.eigh(F @ (F @ G).T)
    pairs = []
    for j in (0, -1):
        v = U[:, j] @ F
        pairs.append((lam[j], v, G @ v, U[:, j]))
    return tuple(pairs)


def proposed(n, m):
    """Algorithm 1 with m Lanczos steps, or with the exact eigenpairs if m is None."""
    def init(problem, x0):
        f, cache, g = evaluate(problem, x0)
        gGg = g @ problem.hvp(problem.hessian_data(x0, cache), g)
        return dict(x=x0, f=f, g=g, gGg=gGg, F=jnp.eye(n) / jnp.sqrt(gGg / (g @ g)))

    def step(problem, state, key):
        x, f, g, gGg, F = state["x"], state["f"], state["g"], state["gGg"], state["F"]
        gg = g @ g
        # BFGS step or GD step
        direction = -((F @ g) @ F)
        f_bfgs, cache_bfgs = problem.objective(x + direction)
        x_new, f_new, cache, ok = lax.cond(
            decreases(problem, x, f, direction, f_bfgs, cache_bfgs, -gg * gg / (4 * gGg)),
            lambda: (x + direction, f_bfgs, cache_bfgs, jnp.asarray(True)), lambda: gd_step(problem, x, f, g, gGg))
        g_new = problem.gradient(x_new, cache)
        hessian_data = problem.hessian_data(x_new, cache)
        if m is None:
            G = problem.hessian(hessian_data)
            pair_1, pair_n = exact_eigenpairs(G, F)
            Gg_new = G @ g_new
        else:
            pair_1, pair_n = lanczos_eigenpairs(problem, hessian_data, F, key, m)
            Gg_new = problem.hvp(hessian_data, g_new)
        (lam_1, v_1, Gv_1, u_1), (lam_n, v_n, Gv_n, u_n) = pair_1, pair_n
        # curvature pair
        coef_1 = jnp.sqrt(jnp.maximum(1.0 / lam_1 - 1.0, 0.0))
        coef_n = jnp.sqrt(jnp.maximum(1.0 - 1.0 / lam_n, 0.0))
        s, y = coef_1 * v_1 + coef_n * v_n, coef_1 * Gv_1 + coef_n * Gv_n
        u = coef_1 * u_1 + coef_n * u_n
        F = jnp.where(jnp.any(s != 0), update_factor(F, s, y, u / jnp.linalg.norm(u)), F)
        return dict(x=x_new, f=f_new, g=g_new, gGg=g_new @ Gg_new, F=F), ok

    return init, step
