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
