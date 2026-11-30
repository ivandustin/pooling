"""Plot the three-seed recall curves and render the 45k summary table."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

MODELS = (
    ("pooler", "Pooler", "#0072B2", "o", "-"),
    ("transformer", "Transformer", "#D55E00", "s", "--"),
    ("aft_simple", "AFT-simple", "#009E73", "^", ":"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    blob = json.loads(args.data.read_text())
    cfg, runs = blob["config"], blob["runs"]
    marks, loads = cfg["marks"], cfg["loads"]
    grouped = {name: [r for r in runs if r["model"] == name] for name, *_ in MODELS}
    assert all(len(g) == 3 for g in grouped.values())

    def avg(name, step, load, metric):
        return 100 * mean(r["points"][str(step)]["scores"][str(load)][metric] for r in grouped[name])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(6.3, 3.35))
    x = [m / 1000 for m in marks]
    metrics = ("accuracy", "all_correct")
    for ri, metric in enumerate(metrics):
        for ci, load in enumerate(loads):
            ax = axes[ri, ci]
            for name, label, color, marker, ls in MODELS:
                v = [avg(name, step, load, metric) for step in marks]
                ax.plot(x, v, color=color, label=label, marker=marker, linestyle=ls,
                        linewidth=1.4, markersize=4, clip_on=False)
            if ri == 0:
                ax.set_title(f"{load} pairs", fontweight="medium")
            if ci == 0:
                ax.set_ylabel(["Per-key correct (%)", "Complete memories (%)"][ri])
            ax.set(ylim=(-3, 103), xlim=(8, 47), yticks=[0, 25, 50, 75, 100], xticks=x)
            ax.grid(axis="y", color="#d9d9d9", linewidth=.6)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_axisbelow(True)
    fig.supxlabel("Optimizer updates (thousands)", y=.035, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False,
               bbox_to_anchor=(.53, 1.0))
    fig.subplots_adjust(left=.09, right=.99, bottom=.14, top=.84, hspace=.24, wspace=.14)
    fig.savefig(args.out / "matched-recall-curve.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    lines = [
        r"\begin{table}[H]",
        r"\centering\small",
        r"\caption{Recall after exactly 45,000 updates: per-key / complete-memory accuracy (\%), averaged over three seeds.}",
        r"\label{tab:matched-recall}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Pairs & Pooler & Transformer & AFT-simple \\",
        r"\midrule",
    ]
    for load in loads:
        scores = [f'{avg(name, marks[-1], load, metrics[0]):.2f} / {avg(name, marks[-1], load, metrics[1]):.2f}'
                  for name, *_ in MODELS]
        lines.append(" & ".join([str(load), *scores]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (args.out / "matched-recall-table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
