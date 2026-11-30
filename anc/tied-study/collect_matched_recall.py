"""Validate and collect nine completed matched-update recall runs."""
import argparse
import json
import math
from pathlib import Path

MODELS = ("pooler", "transformer", "aft_simple")
MARKS = (10_000, 20_000, 30_000, 45_000)
LOADS = (5, 10, 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.run_dir / "config.json").read_text())
    assert not cfg["smoke"] and cfg["seeds"] == [3, 4, 5]
    assert tuple(cfg["loads"]) == LOADS and tuple(cfg["marks"]) == MARKS
    assert cfg["memories_per_load"] == 4096
    assert cfg["baseline_readout"] == "tied_with_bias"
    runs = []
    for name in MODELS:
        for seed in cfg["seeds"]:
            run = json.loads((args.run_dir / f"{name}-{seed}.json").read_text())
            assert (run["model"], run["seed"]) == (name, seed)
            assert run["complete"] and set(run["points"]) == set(map(str, MARKS))
            for mark in MARKS:
                p = run["points"][str(mark)]
                assert p["updates"] == mark and math.isfinite(p["train_loss"])
                for n in LOADS:
                    s = p["scores"][str(n)]
                    assert s["memories"] == 4096
                    assert 0 <= s["all_correct"] <= s["accuracy"] <= 1
            runs.append(run)
    args.out.write_text(json.dumps({"config": cfg, "runs": runs}, indent=2) + "\n")
    worst = max(r["points"]["10000"]["max_absolute_10k_metric_delta"] for r in runs)
    print(f"Collected {len(runs)} runs; largest change in a 10k metric: {100*worst:.4f} pp")


if __name__ == "__main__":
    main()
