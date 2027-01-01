# Optimal Curvature Pairs for BFGS

This repository provides the code and the results of the numerical experiments in the paper [*Optimal Curvature Pairs for BFGS: Global Superlinear and Doubly Exponential Convergence*](https://arxiv.org/abs/2612.45875) by Junichi Kumada, Naoki Marumo, and Akiko Takeda.

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

A LaTeX installation is required to make the figure.

## Figure and table

```bash
uv run python figure_and_table.py
```

This makes the figure and the table of the paper from the saved results and writes them to `figures/`.

## Experiments

```bash
uv run python fetch_data.py    # download the LIBSVM data sets
uv run python run.py           # make all the runs of the paper (several hours)
uv run python run.py --problems quadratic-n100 --methods proposed-inexact bfgs --seeds 0    # make some of them
```

The runs overwrite the saved results in `results/`:

- `iterations.csv`: number of iterations of each run, empty if the run did not reach the required accuracy within 10,000 iterations.
- `curves/<problem>/<method>.csv`: objective value and elapsed time in seconds at each iteration, for the runs shown in the figure.
- `optimal_values.json`: optimal values of the problems in the figure.

The saved results were computed on a computer with an Apple M5 Pro chip and 64 GB RAM.

## Methods

| Name | In the paper |
|---|---|
| `proposed-inexact`, `proposed-exact` | Proposed (inexact) and Proposed (exact) |
| `bfgs` | BFGS |
| `rn` | RN (Rodomanov and Nesterov, 2021) |
| `lyz` | LYZ (Lin, Ye, and Zhang, 2022) |
| `jkrm` | JKRM (Jin, Koppel, Rajawat, and Mokhtari, 2022) |
| `gd` | GD |
