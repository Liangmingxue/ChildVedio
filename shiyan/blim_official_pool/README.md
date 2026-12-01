# ActivityNet V5 on the published BLiM candidate scores

Run from the repository root with `bash shiyan/blim_official_pool/run.sh`. Add
`--prepare-only` to validate the 4,917-query candidate mapping without running models.

The test manifest keeps the local queries and their order, aligns the official score matrix by
video ID, and applies PyTorch `topk(16)` as in BLiM. Ties may differ by sorting backend.
R@16 is 4,592/4,917 with CPU PyTorch. The earlier NumPy comparison counted 4,593.
Ranks below the candidate pool use competition ranking, floored at 17.

The default `--alignment std` centers each official Top-16 score vector at the original
development-set mean cosine score. It multiplies its score differences by the ratio of
the local development and official mean within-query standard deviations. The official
statistic uses the complete evaluation batch's scores without relevance labels. For
`--alignment zscore`, each query is rescaled individually to the local development
reference. Both modes preserve the official candidate order.

Stage 22 recomputes the JEV features and hypotheses with the aligned scores. Existing
hypotheses are keyed by query, clause and fragile type. Only missing verification and
likelihood scores are requested. The original local development split determines the
frozen V5 fusion weights and the BLiM baseline parameters. The script checks that those
V5 weights recover the original local R@1.

The comparison uses the local **Qwen3-VL BLiM⁻ adaptation with a generic-description
prior**, following Stage 21. Its pure, Min-Max and PM scores are reported alongside V5
with paired bootstrap comparisons. The original paper's 71.40% used the authors'
second-stage model and CPN implementation.

`run/aligned_std/results.json` contains the aligned V5 and baseline ranks for each query.
The alternate mode writes to `run/aligned_zscore/`. Score caches are shared across the
alignment modes and the original raw replay stays in `run/results.json`.

## Fusion compatibility audit

From the repository root, run the following command after the original replay has finished.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  /home/omnisky/miniconda3/envs/chart-vllm/bin/python -B \
  shiyan/blim_official_pool/audit_fusion.py
```

`run/fusion_audit.json` verifies both original per-query rank vectors. It holds the official
candidate lists, JEV-selected hypotheses, verification scores and local dev-frozen weights
fixed while changing only the coarse input to V5. The local-cosine arm computes the exact
Stage 22 paragraph-plus-clause score on the official candidates and validates the scorer
against the original Stage 22 list. The temperature arm only reduces the scale of the
official scores, preserving their relative order. The factor comes from the local
checkpoint and is a sensitivity check, not a recovered conversion for the official matrix.
These are fusion-level comparisons. An end-to-end rerun would also regenerate the
JEV-selected hypotheses using the corresponding coarse score features.
