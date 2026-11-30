"""Reproduce the tied-study 10k recall results, then extend to 45k updates."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import time

import jax
import numpy as np
import optax
from flax import nnx

from benchmark import (
    BATCH, CHUNK, CONTEXT, LOADS, LR, NAMES, SEEDS, VOCAB, all_keys,
    check_examples, compiled_training, count, examples, make_baseline,
    make_pool, recall_bank, sanity,
)

MARKS = (10_000, 20_000, 30_000, 45_000)
SAVE_EVERY = 2_000
VERSIONS = ("jax", "jaxlib", "flax", "optax", "numpy")


def atomic_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_state(path, state, rng, record, elapsed, step):
    tmp = path.with_suffix(".part")
    meta = json.dumps(dict(rng=rng.bit_generator.state, record=record, elapsed=elapsed, step=step),
                      allow_nan=False)
    leaves = [np.asarray(x) for x in jax.tree.leaves(state)]
    with tmp.open("wb") as f:
        np.savez(f, meta=np.asarray(meta), *leaves)
    tmp.replace(path)


def load_state(path, template, rng):
    leaves, tree = jax.tree.flatten(template)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        stored = [data[f"arr_{i}"] for i in range(len(leaves))]
    for got, want in zip(stored, leaves):
        assert (got.shape, got.dtype) == (want.shape, want.dtype)
    rng.bit_generator.state = meta["rng"]
    state = jax.tree.unflatten(tree, [jax.device_put(x) for x in stored])
    return state, meta["record"], meta["elapsed"], meta["step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if out == Path(__file__).resolve().parent:
        parser.error("Use a separate output directory, not the published results directory.")
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads(Path(__file__).with_name("results.json").read_text())
    cfg = original["config"]
    assert cfg["baseline_readout"] == "tied_with_bias"
    assert (cfg["batch"], cfg["chunk"], cfg["lr"]) == (BATCH, CHUNK, LR)
    assert tuple(cfg["seeds"]) == SEEDS and tuple(cfg["recall_loads"]) == LOADS
    assert (cfg["recall_context"], cfg["recall_vocab"]) == (CONTEXT, VOCAB)
    versions = {k: importlib.metadata.version(k) for k in VERSIONS}
    if versions != cfg["versions"]:
        raise ValueError(f"Use the published dependency versions, found {versions!r}")
    assert {device.platform for device in jax.devices()} == {"cpu"}
    sanity()
    tests = {
        n: examples(np.random.default_rng(cfg["recall_test_seed_base"] + n), np.full(4096, n))
        for n in LOADS
    }
    check_examples(tests)
    if args.smoke:
        tests = {n: (x[:64], y[:64]) for n, (x, y) in tests.items()}
    marks = (20, 40) if args.smoke else MARKS
    seeds = SEEDS[:1] if args.smoke else SEEDS
    run_cfg = {
        "smoke": args.smoke, "marks": list(marks), "seeds": list(seeds),
        "baseline_readout": cfg["baseline_readout"],
        "batch": BATCH, "chunk": CHUNK, "lr": LR, "loads": list(LOADS),
        "context": CONTEXT, "vocab": VOCAB, "memories_per_load": len(tests[5][0]),
        "train_seed_base": cfg["recall_train_seed_base"], "test_seed_base": cfg["recall_test_seed_base"],
        "versions": versions, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu": next(s.split(": ", 1)[1] for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")),
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
    }
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != run_cfg:
        raise ValueError("Cannot continue in an output directory with a different configuration")
    atomic_json(config_path, run_cfg)
    old = {(r["model"], r["seed"]): r for r in original["runs"] if r["task"] == "recall"}
    for i, seed in enumerate(seeds):
        for name in NAMES[i:] + NAMES[:i]:
            path = out / f"{name}-{seed}.json"
            if path.exists():
                record = json.loads(path.read_text())
                if record.get("complete") and set(record["points"]) == set(map(str, marks)):
                    continue
            ref = old[name, seed]
            if name == "pooler":
                model, hidden = make_pool(CONTEXT, VOCAB, seed, ref["width"])
            else:
                model, hidden = make_baseline(name, CONTEXT, VOCAB, seed)
            params = count(model)
            assert (params, hidden) == (ref["parameters"], ref["hidden"])
            train_seed = cfg["recall_train_seed_base"] + seed
            warm = recall_bank(np.random.default_rng(train_seed))
            rng = np.random.default_rng(train_seed)
            state, runner = compiled_training(model, optax.adam(LR))
            run = runner.lower(state, *warm).compile()
            jax.block_until_ready(run(state, *warm))
            print(f"START {name} seed={seed} params={params}", flush=True)
            record = dict(model=name, seed=seed, parameters=params, hidden=hidden,
                          points={}, complete=False)
            elapsed, done = 0., 0
            checkpoint = path.with_suffix(".npz")
            if checkpoint.exists():
                state, record, elapsed, done = load_state(checkpoint, state, rng)
                assert (record["model"], record["seed"], record["parameters"], record["hidden"]) == (
                    name, seed, params, hidden)
                print(f"RESUME {name} seed={seed} from {done}", flush=True)
            for steps in range(done + CHUNK, marks[-1] + 1, CHUNK):
                t0 = time.perf_counter()
                state, loss = run(state, *recall_bank(rng))
                jax.block_until_ready((state, loss))
                elapsed += time.perf_counter() - t0
                if steps in marks:
                    nnx.update(model, state[0])
                    scores = {str(n): all_keys(model, x, n) for n, (x, _) in tests.items()}
                    point = dict(seconds=elapsed, updates=steps, train_loss=float(loss[-1]), scores=scores)
                    if steps == 10_000:
                        orig = ref["points"]["10000u"]["scores"]
                        error = max(abs(v - orig[n][k]) for n, s in scores.items() for k, v in s.items())
                        point["max_absolute_10k_metric_delta"] = error
                        print(f"REPEAT {name} seed={seed} max metric delta {error:.6g}", flush=True)
                        if error > .005:
                            print("WARNING: 10k metric difference exceeds 0.5 percentage points", flush=True)
                    record["points"][str(steps)] = point
                    record["complete"] = steps == marks[-1]
                    atomic_json(path, record)
                    print(f"POINT {name} seed={seed} {steps} {elapsed:.1f}s", flush=True)
                if steps < marks[-1] and (steps % SAVE_EVERY == 0 or steps in marks):
                    save_state(checkpoint, state, rng, record, elapsed, steps)
                if steps not in marks and steps % SAVE_EVERY == 0:
                    print(f"PROGRESS {name} seed={seed} {steps} {elapsed:.1f}s", flush=True)
            checkpoint.unlink(missing_ok=True)
            print(f"DONE {path.name}", flush=True)


if __name__ == "__main__":
    main()
