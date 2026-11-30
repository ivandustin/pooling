# One Vector, Shared Weights: A Pooling Model for Prediction and Recall

Research paper by Ivan Dustin Bilon. The default model pools context into one vector and scores a normalized hidden vector with part of its input embedding table. The experiments compare it with a two-block Transformer and AFT-simple, both with tied input and output weights.

- [Paper (PDF)](last-token-pooling.pdf)
- [LaTeX source](last-token-pooling.tex)
- [Reproduce the new benchmarks](anc/tied-study/README.md)
- [Per-seed results](anc/tied-study/results.json)
- [Matched-update recall results](anc/tied-study/matched-recall.json)
