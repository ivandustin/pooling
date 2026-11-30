"""Build verified tables and an aggregate record from a complete fresh run."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

MODELS = ("pooler", "transformer", "aft_simple")
TASKS = ("shakespeare", "alice", "recall")
NAMES = {"shakespeare": "Shakespeare", "alice": "Alice", "recall": "Recall"}
BUDGETS = {"60s": "60 seconds", "300s": "300 seconds", "10000u": "10,000 updates"}
ROW = r" \\"


def stats(xs, digits=2):
    return rf"\pmv{{{mean(xs):.{digits}f}}}{{{stdev(xs):.{digits}f}}}"


def table(caption, label, columns, header, rows):
    return "\n".join([
        r"\begin{table}[H]", r"\centering\small",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(header) + ROW,
        r"\midrule", *(" & ".join(row) + ROW for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    cfg = json.loads((args.results / "config.json").read_text())
    assert not cfg["smoke"] and cfg["baseline_readout"] == "tied_with_bias"
    assert cfg["seeds"] == [3, 4, 5]
    assert cfg["batch"] == 64 and cfg["lr"] == 3e-4
    rows = {}
    for task in TASKS:
        marks = ["60s", "10000u"] if task != "recall" else ["60s", "300s", "10000u"]
        for model in MODELS:
            for seed in cfg["seeds"]:
                row = json.loads((args.results / f"{task}-{model}-{seed}.json").read_text())
                assert (row["task"], row["model"], row["seed"]) == (task, model, seed)
                assert 99_000 <= row["parameters"] <= 100_000
                assert set(row["points"]) == set(marks)
                for mark in marks:
                    p = row["points"][mark]
                    assert math.isfinite(p["train_loss"])
                    if mark.endswith("s"):
                        assert p["seconds"] >= int(mark[:-1])
                    else:
                        assert p["updates"] == 10000
                    scores = p["scores"]
                    if task == "recall":
                        assert set(scores) == {"5", "10", "20"}
                        for v in scores.values():
                            assert v["memories"] == 4096 and 0 <= v["all_correct"] <= v["accuracy"] <= 1
                    else:
                        assert scores["windows"] == cfg["datasets"][task]["splits"][-1] - 32
                        assert math.isclose(scores["perplexity"], math.exp(scores["loss"]))
                rows[task, model, seed] = row

    def selection(task, model):
        return [rows[task, model, s] for s in cfg["seeds"]]

    def values(task, model, mark, metric, load=None):
        return [r["points"][mark]["scores"][metric] if load is None else
                100 * r["points"][mark]["scores"][str(load)][metric]
                for r in selection(task, model)]

    blob = {"config": cfg, "runs": list(rows.values())}
    (args.out / "anc/tied-study/results.json").write_text(json.dumps(blob, indent=2) + "\n")
    models = ["Pooler", "Transformer", "AFT-simple"]
    p_rows = []
    for t in TASKS:
        for m in MODELS:
            assert len({(r["parameters"], r["hidden"], r["width"]) for r in selection(t, m)}) == 1
        model_rows = [selection(t, m)[0] for m in MODELS]
        p_rows.append([NAMES[t]] + [f'{r["parameters"]:,} ({r["hidden"]})' for r in model_rows])
    tex = table("Trainable parameters, with feed-forward hidden width in parentheses. For the baselines the width is per block.",
                "tab:sizes", "lrrr", ["Task"] + models, p_rows)

    ppl = []
    for task in TASKS[:2]:
        for budget in ["60s", "10000u"]:
            ppl.append([NAMES[task], BUDGETS[budget]] +
                       [stats(values(task, m, budget, "perplexity"), 3) for m in MODELS])
    tex += table("Test perplexity (lower is better): mean and sample standard deviation across three seeds.",
                 "tab:perplexity", "llrrr", ["Corpus", "Budget"] + models, ppl)
    recall = []
    for budget in ["60s", "300s", "10000u"]:
        for load in [5, 10, 20]:
            recall.append([BUDGETS[budget] if load == 5 else "", str(load)] +
                          [f'{mean(values("recall", m, budget, "accuracy", load)):.2f} / '
                           f'{mean(values("recall", m, budget, "all_correct", load)):.2f}'
                           for m in MODELS])
    tex += table(r"Mixed-load recall: per-key accuracy / complete-memory accuracy (\%), averaged over three seeds. All runs use the same 4,096 memories per load.",
                 "tab:recall", "lrrrr", ["Budget", "Pairs"] + models, recall)

    timing = []
    for task, budget in [("shakespeare", "60s"), ("alice", "60s"), ("recall", "60s"), ("recall", "300s")]:
        timing.append([NAMES[task], BUDGETS[budget]] + [
            f'{mean(r["points"][budget]["updates"] for r in selection(task, m)):,.0f}' for m in MODELS
        ])
    tex += table("Mean optimizer updates at the first completed training chunk at or after each elapsed-time cutoff.",
                 "tab:speed", "llrrr", ["Task", "Budget"] + models, timing)
    (args.out / "fresh-results.tex").write_text(tex)
    for load in [5, 10, 20]:
        print("query blind", load, values("recall", "pooler", "60s", "query_blind_ceiling", load)[0])
    print(tex)


if __name__ == "__main__":
    main()

