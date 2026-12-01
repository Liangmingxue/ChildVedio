# V5 with the official BLiM second-stage checkpoint

This experiment uses the aligned ActivityNet official Top-16 lists and replaces the
Qwen3-VL verifier with `OpenGVLab/VideoChat-Flash-Qwen2-7B_res448`. The video inputs
are the authors' published, precomputed 16-frame ActivityNet features. The Stage 22
JEV decisions, GRPO hypotheses, answer formats and two forced-choice permutations
are held fixed. Both verifiers use the same Stage 22 PM fusion and search grid.
The primary VideoChat result uses weights fit only on the 500 original development
queries. The Qwen weights are also applied unchanged as a separate transfer control.
The 4,917 test queries are scored by both variants after the development weights are fixed.
The authors' checkpoint is run in FP16 with PyTorch SDPA and the BLiM model class.
The published 71.40% is the reference for the authors' likelihood scorer.

Run `bash shiyan/blim_official_pool/videochat/run.sh` to download or resume assets,
extract only used videos, smoke-test a development and an evaluation query and process
two resumable GPU shards. The smoke test compares the fast last-position scoring
with the official model's full logits on the actual answer tokens.
The runtime uses a project-local venv with Transformers 4.48.3 and the already installed
PyTorch. It also needs timm, decord, av, imageio and OpenCV for the official model imports.
Model and feature downloads go to `assets/`. Raw per-query scores, report and state
go to `runtime/`. New VideoChat scores use separate files from the Qwen scores and store a signature of
the query, candidates and hypotheses. `runtime/results.json` reports both calibration
variants and their paired R@1 differences from the Qwen run.
