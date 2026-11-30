# Tied, normalized pooler benchmark

This comparison uses tied input and output weights for all three models. The Transformer and AFT-simple retain a separate output bias and use the saved weights to widen their feed-forward layers. All three models start from random weights. No earlier scores or checkpoints are loaded. Helper code for the baselines and data routines is shared with the earlier experiment.

Run on Linux from the pooling checkout:

```sh
git clone https://github.com/ivandustin/llm.git
git -C llm checkout 002ccabcb90cef25ab25678a90fea81e36876651
curl -fL https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11-0.txt -o alice-raw.txt
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r anc/requirements-tested.txt
export PYTHONPATH="$PWD/llm" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u anc/tied-study/benchmark.py --shakespeare llm/data/shakespeare.txt \
  --alice alice-raw.txt --out reproduction
python anc/tied-study/tables.py reproduction
pdflatex -halt-on-error last-token-pooling.tex
pdflatex -halt-on-error last-token-pooling.tex
```

The script checks Alice's source blob and records both text hashes. Each model is evaluated at a matched update count and at elapsed-time checkpoints; time excludes compilation, warm-up and evaluation. Stop any competing experiments before comparing elapsed times. The model and data seeds are fixed. Timing and the update counts reached at the time limits can change with the machine. Completed model/seed runs are saved individually; rerunning with the same configuration continues from the next unfinished run. The optional `--smoke` is only an end-to-end check, not a source of reported scores.

## Matched-update recall follow-up

In the same environment and with the same pinned helper checkout, run:

```sh
python -u anc/tied-study/matched_recall.py --out matched-recall-run
```

This reruns only recall from random weights, with the original three seeds,
training batches, and 4,096 held-out memories per load. It saves all-keys
evaluation at exactly 10,000, 20,000, 30,000, and 45,000 updates. It compares
the 10,000-update point with `results.json`. The runner checkpoints model
weights, Adam state, and the data RNG every 2,000 updates. A rerun skips
completed model/seed runs and resumes an interrupted run from its checkpoint.
It does not rewrite the original timed results.

The committed `matched-recall.json` contains the follow-up configuration and
per-seed scores. To collect it from a completed run, use

```sh
python anc/tied-study/collect_matched_recall.py matched-recall-run anc/tied-study/matched-recall.json
```

To regenerate the learning curve and table from this file
(requires Matplotlib for the chart), run from the repository root:

```sh
python anc/tied-study/plot_matched_recall.py anc/tied-study/matched-recall.json
```
