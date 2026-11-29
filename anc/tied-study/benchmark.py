"""Train a tied, normalized pooler and two baselines from scratch."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np
import optax
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aft-recall"))
from compare_recall import bank as recall_bank, check_examples
from language_comparison import AFTBlock, full_score, load_data, sanity
from recall_data import CONTEXT, VOCAB, LOADS, all_keys, examples
from experiments.benchmark import count
from experiments.capabilities import ProbeTransformer
from experiments.last_token_probe import TokenInteraction
from experiments.longer_training_100k import training_batch
from experiments.positional_encoding import SinusoidalPositions
from experiments.speed_benchmark import compiled_training

NAMES = ("pooler", "transformer", "aft_simple")
BATCH, CHUNK, LR = 64, 20, 3e-4
SEEDS = (3, 4, 5)


class TiedReadout(nnx.Module):
    def __init__(self, token, bias, hidden, seed):
        self.token = token
        self.bias = bias
        self.hidden = hidden
        self.norm = nnx.LayerNorm(hidden, epsilon=1e-5, use_fast_variance=False,
                                  rngs=nnx.Rngs(seed))

    def __call__(self, h):
        return self.norm(h) @ self.token.embedding[...][:, :self.hidden].T + self.bias[...]


class SharedReadout(nnx.Module):
    """Use the full input table to score the already-normalized last state."""
    def __init__(self, token, bias):
        self.token = token
        self.bias = bias

    def __call__(self, h):
        return self.token.attend(h) + self.bias[...]


def make_baseline(name, context, vocab, seed):
    width = 64

    def build(hidden):
        model = ProbeTransformer(vocab, context, width, nnx.Rngs(seed),
                                 depth=2, ff_hidden=hidden)
        model.position = SinusoidalPositions(width)
        if name == "aft_simple":
            rng = nnx.Rngs(seed)
            model.token = nnx.Embed(vocab, width, rngs=rng)
            model.blocks = nnx.List([AFTBlock(width, hidden, rng) for _ in range(2)])
            model.norm = nnx.LayerNorm(width, rngs=rng)
        model.head = SharedReadout(model.token, model.head.bias)
        assert model.head.token is model.token
        return model

    base = count(build(1))
    per_unit = 2 * (2 * width + 1)
    hidden = 1 + (100_000 - base) // per_unit
    model = build(hidden)
    assert count(model) == base + (hidden - 1) * per_unit
    return model, hidden


def make_pool(context, vocab, seed, width):
    base = (context + vocab + 4) * width + vocab
    hidden = min(width, (100_000 - base) // (width + 3))
    model = TokenInteraction(seed, "token_product_norm_query_learned", hidden, 1,
                             context, vocab, width=width)
    head = model.base.fn
    token = model.base.embeds.embeds[1]
    head.b = TiedReadout(token, head.b.bias, hidden, seed)
    assert head.b.token is token
    assert count(model) == base + (width + 3) * hidden
    return model, hidden


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shakespeare", type=Path, required=True)
    p.add_argument("--alice", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    corpora = {name: load_data(name, getattr(args, name)) for name in ("shakespeare", "alice")}
    tests = {n: examples(np.random.default_rng(431900 + n), np.full(4096, n)) for n in LOADS}
    check_examples(tests)
    if args.smoke:
        tests = {n: (x[:64], y[:64]) for n, (x, y) in tests.items()}
    assert {device.platform for device in jax.devices()} == {"cpu"}
    sanity()
    cfg = dict(
        datasets={k: m | {"vocab": v} for k, (_, v, m) in corpora.items()},
        batch=BATCH, chunk=CHUNK, lr=LR, seeds=[3] if args.smoke else list(SEEDS),
        baseline_readout="tied_with_bias",
        language_context=32, recall_context=CONTEXT, recall_vocab=VOCAB, recall_loads=list(LOADS),
        recall_test_seed_base=431900, recall_train_seed_base=431000, smoke=args.smoke,
        language_seconds=60, recall_seconds=[60, 300], fixed_updates=10000,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        cpu=next(s.split(": ", 1)[1] for s in Path("/proc/cpuinfo").read_text().splitlines()
                 if s.startswith("model name")),
        versions={k: importlib.metadata.version(k) for k in ("jax", "jaxlib", "flax", "optax", "numpy")})
    cfg_path = args.out / "config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != cfg:
        raise ValueError("Cannot continue with a different benchmark configuration")
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    for task in ("shakespeare", "alice", "recall"):
        is_recall = task == "recall"
        if is_recall:
            context, vocab, width = CONTEXT, VOCAB, 256
            def bank(rng):
                return recall_bank(rng)
            def evaluate(model):
                return {str(n): all_keys(model, x, n) for n, (x, _) in tests.items()}
        else:
            (train, _, test), vocab, _ = corpora[task]
            context, width = 32, 280
            def bank(rng):
                chunks = [training_batch("language", rng, train) for _ in range(CHUNK)]
                return jax.device_put(tuple(np.stack(x) for x in zip(*chunks)))
            def evaluate(model):
                return full_score(model, test[:256] if args.smoke else test)

        timed = [0] if args.smoke else ([60, 300] if is_recall else [60])
        fixed = 40 if args.smoke else cfg["fixed_updates"]
        for i, seed in enumerate(cfg["seeds"]):
            for name in NAMES[i:] + NAMES[:i]:
                path = args.out / f"{task}-{name}-{seed}.json"
                if path.exists():
                    continue
                if name == "pooler":
                    model, hidden = make_pool(context, vocab, seed, width)
                else:
                    model, hidden = make_baseline(name, context, vocab, seed)
                params = count(model)
                assert 99_000 <= params <= 100_000, (task, name, params)
                train_seed = 431000 + seed if is_recall else seed
                rng = np.random.default_rng(train_seed)
                warm = bank(np.random.default_rng(train_seed))
                state, runner = compiled_training(model, optax.adam(LR))
                run = runner.lower(state, *warm).compile()
                jax.block_until_ready(run(state, *warm))  # discard warm-up update
                print(f"START {task} {name} seed={seed} params={params}", flush=True)
                points, steps, elapsed, paused = {}, 0, 0., 0.
                started = time.perf_counter()
                while len(points) < len(timed) + 1:
                    state, loss = run(state, *bank(rng))
                    jax.block_until_ready((state, loss))
                    steps += CHUNK
                    elapsed = time.perf_counter() - started - paused
                    due = [f"{t}s" for t in timed if elapsed >= t and f"{t}s" not in points]
                    if steps == fixed:
                        due.append(f"{fixed}u")
                    if due:
                        eval_started = time.perf_counter()
                        assert np.isfinite(float(loss[-1]))
                        nnx.update(model, state[0])
                        point = dict(seconds=elapsed, updates=steps, train_loss=float(loss[-1]),
                                     scores=evaluate(model))
                        paused += time.perf_counter() - eval_started
                        for label in due:
                            points[label] = point
                            print(task, name, seed, label, steps, round(elapsed, 3), flush=True)
                    if steps % 2000 == 0:
                        print(f"PROGRESS {task} {name} seed={seed} {steps} updates {elapsed:.1f}s", flush=True)
                row = dict(task=task, model=name, seed=seed, parameters=params, hidden=hidden,
                           width=width if name == "pooler" else 64, points=points)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
                tmp.replace(path)
                print(f"DONE {path.name}", flush=True)


if __name__ == "__main__":
    main()

