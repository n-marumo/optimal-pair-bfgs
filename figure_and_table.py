"""Make the figure and the table from the results in results/."""

import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

import run

matplotlib.use("Agg")
OUTPUT = Path(__file__).parent / "figures"

SENSIT_NAMES = {f"sensit-{version}": f"sensit ({version})" for version in ("acoustic", "seismic", "combined")}
# (problem, data set, N, n)
TABLE_GROUPS = [
    [(f"quadratic-n{n}", "", None, n) for n in (100, 200, 500, 1000)],
    [(f"log-trace-exp-n{n}", "", None, n) for n in (100, 200, 500, 1000)],
    [(f"logistic-{dataset}", SENSIT_NAMES.get(dataset, dataset), N, n) for dataset, N, n in (
        ("poker", 25010, 100), ("vowel", 528, 110), ("segment", 2310, 133), ("sensit-acoustic", 78823, 150),
        ("sensit-seismic", 78823, 150), ("pendigits", 7494, 160),
        ("satimage", 4435, 216), ("sensit-combined", 78823, 300), ("connect-4", 67557, 378), ("covtype", 581012, 378),
        ("letter", 15000, 416), ("sensorless", 58509, 528), ("dna", 2000, 540))],
]
GROUP_NAMES = ["Quadratic", "Log-trace-exp", "Logistic regression"]
GROUP_LABELS = ["eq:exp-quadratic", "eq:exp-logsumexp", "eq:exp-logistic"]
PROPOSED = {"proposed-inexact": "inexact", "proposed-exact": "exact"}
BASELINES = {"bfgs": ("BFGS", "C0", "-"), "rn": ("RN", "C1", "--"), "lyz": ("LYZ", "C3", "-."),
             "jkrm": ("JKRM", "C2", ":"), "gd": ("GD", "C4", (0, (3, 1, 1, 1, 1, 1)))}

FIGURE_TITLES = ["Quadratic ($n = 1000$)", "Log-trace-exp ($n = 1000$)", r"\texttt{vowel}", r"\texttt{covtype}"]
WIDTH, HEIGHT = 6.5, 2.995  # inches
LEFT, RIGHT, BOTTOM, TOP = 0.46, 0.04, 0.345, 0.22
WSPACE, HSPACE = 0.08, 0.467
X_MARGIN = 0.05
FONT_SIZE, TICK_FONT_SIZE = 9, 8
LINE_WIDTH_PROPOSED, LINE_WIDTH_BASELINES = 2.0, 1.4
X_RANGE = 3
Y_LIMITS, Y_TICKS = (1e-12, 1e1), [1e-12, 1e-8, 1e-4, 1]


def line_style(method):
    if method in PROPOSED:
        return dict(label=rf"\textsf{{\textbf{{Proposed}}}} ({PROPOSED[method]})", color="black",
                    linestyle="-" if method == "proposed-inexact" else "--", linewidth=LINE_WIDTH_PROPOSED)
    name, color, style = BASELINES[method]
    return dict(label=rf"\textsf{{{name}}}", color=color, linestyle=style, linewidth=LINE_WIDTH_BASELINES)


def set_plot_style():
    sns.set_theme(context="notebook")
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif",
        "axes.labelsize": FONT_SIZE, "axes.titlesize": FONT_SIZE, "legend.fontsize": FONT_SIZE,
        "xtick.labelsize": TICK_FONT_SIZE, "ytick.labelsize": TICK_FONT_SIZE,
        "axes.titlepad": 4, "axes.labelpad": 2, "xtick.major.pad": 1,
        "ytick.major.size": 0, "ytick.major.pad": 2,
        "grid.linewidth": 0.6, "axes.linewidth": 0.8,
    })


def make_figure():
    set_plot_style()
    fig, axes = plt.subplots(2, len(FIGURE_TITLES), figsize=(WIDTH, HEIGHT), sharey=True)
    fig.subplots_adjust(left=LEFT / WIDTH, right=1 - RIGHT / WIDTH, bottom=BOTTOM / HEIGHT, top=1 - TOP / HEIGHT,
                        wspace=WSPACE, hspace=HSPACE)
    optimal_values = json.loads((run.RESULTS / "optimal_values.json").read_text())
    for problem, title, column in zip(run.FIGURE_PROBLEMS, FIGURE_TITLES, axes.T):
        runs = {}
        for method in [*PROPOSED, *BASELINES]:
            with open(run.RESULTS / "curves" / problem / f"{method}.csv") as file:
                runs[method] = [(int(r["iteration"]), float(r["time"]), float(r["objective"]))
                                for r in csv.DictReader(file)]
        f_opt = min(optimal_values[problem], min(row[2] for rows in runs.values() for row in rows))
        for i, ax in enumerate(column):
            x_max = X_RANGE * runs["proposed-inexact"][-1][i]
            for method, rows in runs.items():
                ax.plot(*zip(*[(row[i], row[2] - f_opt) for row in rows if row[2] > f_opt and row[i] <= x_max]),
                        **line_style(method))
            ax.set_xlim(-X_MARGIN * x_max, x_max)
            ax.set_yscale("log")
            ax.set_ylim(*Y_LIMITS)
            ax.set_yticks(Y_TICKS)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
            ax.set_xlabel(["Iteration $k$", "Elapsed time (s)"][i])
        column[0].set_title(title)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$f(x_k) - f_*$")
    fig.savefig(OUTPUT / "fig-experiments.pdf")
    plt.close(fig)


def make_legend():
    set_plot_style()
    fig = plt.figure(figsize=(WIDTH, 0.5))
    methods = [*PROPOSED, *BASELINES]
    legend = fig.legend(handles=[Line2D([], [], **line_style(m)) for m in methods], loc="center", ncol=len(methods),
                        framealpha=1, handlelength=2.0, columnspacing=1.2, handletextpad=0.4, borderpad=0.31)
    legend.get_frame().set_linewidth(0.5)
    fig.savefig(OUTPUT / "fig-experiments-legend.pdf", bbox_extra_artists=[legend], bbox_inches="tight",
                pad_inches=0.01)
    plt.close(fig)


def make_table():
    iterations = {}
    for (problem, method, _), k in run.read_iterations().items():
        iterations.setdefault(problem, {}).setdefault(method, []).append(k)
    lines = [r"\toprule",
             rf"& & & \multicolumn{{{len(PROPOSED)}}}{{c}}{{\textsf{{Proposed}}}} " + "& " * len(BASELINES) + r"\\",
             rf"\cmidrule(lr){{4-{3 + len(PROPOSED)}}}",
             " & ".join(["Problem", "$N$", "$n$", *PROPOSED.values(),
                         *(rf"\textsf{{{name}}}" for name, _, _ in BASELINES.values())]) + r" \\"]
    columns = 3 + len(PROPOSED) + len(BASELINES)
    for group_name, label, group in zip(GROUP_NAMES, GROUP_LABELS, TABLE_GROUPS):
        group_name = rf"{group_name}~\cref{{{label}}}"
        lines.append(r"\midrule")
        if group[0][1]:
            lines.append(group_name + " &" * (columns - 1) + r" \\")
        for row, (problem, dataset, N, n) in enumerate(group):
            runs = [iterations[problem][method] for method in [*PROPOSED, *BASELINES]]
            means = [None if None in ks else round(sum(ks) / len(ks)) for ks in runs]
            # the two smallest in bold
            second = sorted(k for k in means if k is not None)[1]
            cells = ["---" if k is None else rf"\textbf{{{k}}}" if k <= second else str(k) for k in means]
            name = rf"\quad \texttt{{{dataset}}}" if dataset else group_name if row == 0 else ""
            lines.append(" & ".join([name, str(N or ""), str(n), *cells]) + r" \\")
    lines.append(r"\bottomrule")
    columns = "@{}l" + "r" * (columns - 1) + "@{}"
    (OUTPUT / "tab-iterations.tex").write_text(
        "\n  ".join([rf"\begin{{tabular}}{{{columns}}}", *lines]) + "\n\\end{tabular}\n")


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    make_figure()
    make_legend()
    make_table()
