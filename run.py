"""Run the experiments and save the results in results/."""

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from methods.bfgs import bfgs
from methods.gd import gd
from methods.jkrm import jkrm
from methods.lyz import lyz
from methods.proposed import proposed
from methods.rn import rn
from problems.log_trace_exp import make_log_trace_exp
from problems.logistic import DATASETS, make_logistic
from problems.quadratic import make_quadratic

jax.config.update("jax_enable_x64", True)

RESULTS = Path(__file__).parent / "results"
REL_TOL = 1e-8
MAX_ITERATIONS = 10000

PROBLEMS = {f"quadratic-n{n}": (make_quadratic, dict(n=n, condition_number=1e8))
            for n in (100, 200, 500, 1000)}
PROBLEMS |= {f"log-trace-exp-n{n}": (make_log_trace_exp, dict(n=n, p=100, gamma=1e-6, min_scale=1e-4))
             for n in (100, 200, 500, 1000)}
PROBLEMS |= {f"logistic-{dataset}": (make_logistic, dict(dataset=dataset, gamma=1e-6))
             for dataset in DATASETS}
METHODS = {
    "proposed-inexact": (proposed, dict(m=3)),
    "proposed-exact": (proposed, dict(m=None)),
    "bfgs": (bfgs, {}),
    "rn": (rn, {}),
    "lyz": (lyz, {}),
    "jkrm": (jkrm, {}),
    "gd": (gd, {}),
}
USES_L = ("bfgs", "rn", "lyz", "jkrm")
FIGURE_PROBLEMS = ("quadratic-n1000", "log-trace-exp-n1000", "logistic-vowel", "logistic-covtype")


def is_deterministic(problem_name, method_name):
    return problem_name.startswith("logistic") and method_name in ("proposed-exact", "bfgs", "gd")


def initial_point(problem_name, n, key):
    if problem_name.startswith("logistic"):
        return jnp.zeros(n)
    v = jax.random.normal(key, (n,))
    return v / jnp.linalg.norm(v)


def optimal_value(problem):
    if problem.known_optimal_value is not None:
        return problem.known_optimal_value

    @jax.jit
    def newton(x):
        f, cache = problem.objective(x)
        g = problem.gradient(x, cache)
        G = problem.hessian(problem.hessian_data(x, cache))
        return f, g, -jax.scipy.linalg.solve(G, g, assume_a="pos")

    x, best = np.zeros(problem.n), np.inf
    for _ in range(100):
        f, g, direction = newton(x)
        best, squared_decrement = min(best, float(f)), -float(g @ direction)
        if squared_decrement <= 1e-24:
            break
        step_size = 1.0
        while (float(problem.objective(x + step_size * direction)[0])
               > float(f) - 0.25 * step_size * squared_decrement and step_size > 1e-12):
            step_size /= 2
        x = x + step_size * direction
    return min(best, float(problem.objective(x)[0]))


def solve(problem, x0, method, key, rel_tol, max_iterations):
    """Run a method from x0 until |g_k| <= rel_tol |g_0|."""
    init, step = method

    @jax.jit
    def iterate(problem, state, key):
        key, key_step = jax.random.split(key)
        state, ok = step(problem, state, key_step)
        return state, ok, key

    state = jax.block_until_ready(jax.jit(init)(problem, x0))
    jax.block_until_ready(iterate(problem, state, key))  # compile
    rows, elapsed = [(0, 0.0, float(state["f"]))], 0.0
    target = rel_tol * float(jnp.linalg.norm(state["g"]))
    for k in range(1, max_iterations + 1):
        start = time.perf_counter()
        state, ok, key = jax.block_until_ready(iterate(problem, state, key))
        elapsed += time.perf_counter() - start
        if not ok:
            break
        rows.append((k, elapsed, float(state["f"])))
        if float(jnp.linalg.norm(state["g"])) <= target:
            return rows, True
    return rows, False


def read_iterations():
    path = RESULTS / "iterations.csv"
    if not path.exists():
        return {}
    with open(path) as file:
        return {(r["problem"], r["method"], int(r["seed"])): int(r["iterations"]) if r["iterations"] else None
                for r in csv.DictReader(file)}


def save_iterations(problem_name, method_name, seed, iterations):
    saved = read_iterations() | {(problem_name, method_name, seed): iterations}
    order = [list(PROBLEMS), list(METHODS)]
    with open(RESULTS / "iterations.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["problem", "method", "seed", "iterations"])
        for p, m, s in sorted(saved, key=lambda run: (order[0].index(run[0]), order[1].index(run[1]), run[2])):
            writer.writerow([p, m, s, saved[p, m, s]])


def save_curve(problem_name, method_name, rows):
    path = RESULTS / "curves" / problem_name / f"{method_name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["iteration", "time", "objective"])
        writer.writerows((k, f"{elapsed:.6g}", f) for k, elapsed, f in rows)


def save_optimal_value(problem_name, problem):
    path = RESULTS / "optimal_values.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(saved | {problem_name: optimal_value(problem)}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run the experiments of the paper.")
    parser.add_argument("--problems", nargs="+", default=list(PROBLEMS), choices=list(PROBLEMS), metavar="P")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS), metavar="M")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), metavar="S")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for problem_name in args.problems:
        make, params = PROBLEMS[problem_name]
        problem = make(**params)
        if problem_name in FIGURE_PROBLEMS:
            save_optimal_value(problem_name, problem)
        for method_name in args.methods:
            make, params = METHODS[method_name]
            method = make(problem.n, **params, **(dict(L=problem.L) if method_name in USES_L else {}))
            for seed in args.seeds:
                if seed > 0 and is_deterministic(problem_name, method_name):
                    continue
                key_x0, key_method = jax.random.split(jax.random.key(seed))
                rows, converged = solve(problem, initial_point(problem_name, problem.n, key_x0), method, key_method,
                                        REL_TOL, MAX_ITERATIONS)
                iterations, elapsed, _ = rows[-1]
                save_iterations(problem_name, method_name, seed, iterations if converged else None)
                if seed == 0 and problem_name in FIGURE_PROBLEMS:
                    save_curve(problem_name, method_name, rows)
                print(f"{problem_name} {method_name} seed {seed}: {'converged' if converged else 'stopped'} after "
                      f"{iterations} iterations, {elapsed:.2f} s", flush=True)


if __name__ == "__main__":
    main()
