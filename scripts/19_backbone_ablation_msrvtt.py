"""Stage 19: Single-GPU (GPU 0 ONLY) 3-Tier Backbone Scaling Ablation on MSR-VTT 1K-A (1,000 x 1,000).

Evaluates three retriever backbones across two orders of magnitude under a unified, leak-free
protocol on MSR-VTT 1K-A JSFusion test set (1,000 queries x 1,000 videos), strictly pinned to GPU 0:
  - Tier 1 (150M) : CLIP4Clip (ViT-B/32)
  - Tier 2 (2B)   : Qwen/Qwen3-VL-Embedding-2B
  - Tier 3 (8B)   : Qwen/Qwen3-VL-Embedding-8B

Strict GPU 0 isolation & memory hygiene:
  - Queries GPU 0 UUID via nvidia-smi and binds CUDA_VISIBLE_DEVICES exclusively to GPU 0.
  - Phase 1 (2B & 8B embedding extraction) and Phase 2 (LoRA-JEV router & GRPO counterfactual
    generation) each execute in dedicated child subprocesses that exit cleanly before Phase 3,
    releasing 100% of PyTorch CUDA context memory before vLLM starts on GPU 0.
  - Uses Gallery-8 disjoint train holdout (queries/videos 8000..8999: 500 dev + 500 calib,
    1,000 x 1,000 gallery matching 1K-A scale and unseen by LoRA-JEV) for leak-free fusion
    tuning and Temperature / CRC / NP-CRC calibration.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "data/models/router-python-deps"),
    str(ROOT / "data/msrvtt/source/python-deps"),
]


def _get_gpu_uuid(gpu_index: int = 0) -> str:
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()


def _clean_gpu_env(gpu_uuid: str) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        env.pop(k, None)
    env["HF_HUB_OFFLINE"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    return env


MODEL_ROOT = Path("/media/omnisky/11D1C4300244251B1/xlm/model")
EMBED_BACKBONES = [
    ("qwen3vl_emb_2b", MODEL_ROOT / "Qwen3-VL-Embedding-2B", 10),
    ("qwen3vl_emb_8b", MODEL_ROOT / "Qwen3-VL-Embedding-8B", 4),
]
ALL_TIERS = ["clip4clip_vit_b32_150m", "qwen3vl_emb_2b", "qwen3vl_emb_8b"]
DEFAULT_INST = "Represent the user's input."
RETR_INST = "Retrieve relevant videos matching the video caption."
CALLS_PER_QUERY_GRID = [3, 5, 8, 10, 12, 16, 20, 25, 32]


def _match_punct(qtext: str, hyps: list[str]) -> list[str]:
    q = (qtext or "").strip()
    out = []
    for h in hyps:
        s = (h or "").strip()
        if not s:
            continue
        if q and q[-1] not in ".!?":
            s = s.rstrip(".!?").strip()
        if s and s.lower() != q.lower():
            out.append(s)
    return out


# =============================================================================
# Subprocess Worker 1: Single-GPU (GPU 0) Embedding Extraction
# =============================================================================
def run_embed_worker(args) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from tqdm import tqdm
    from transformers import AutoProcessor, Qwen3VLModel
    from cvr.data import load_frame_paths
    from cvr.utils import read_json

    def _pool_last_token(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        flipped = attention_mask.flip(dims=[1])
        last_pos = flipped.argmax(dim=1)
        col = attention_mask.shape[1] - last_pos - 1
        row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
        emb = hidden_state[row, col].float()
        return F.normalize(emb, p=2, dim=-1)

    def _load_pil_frames(frames_dir: str, video_id: str, n_frames: int = 12, max_side: int = 336) -> list[Image.Image]:
        paths = load_frame_paths(frames_dir, video_id, n_frames)
        if not paths:
            raise FileNotFoundError(f"No frames for {video_id} in {frames_dir}")
        imgs = []
        for p in paths:
            im = Image.open(p).convert("RGB")
            im.thumbnail((max_side, max_side))
            imgs.append(im)
        return imgs

    device = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1, f"Expected strictly 1 visible GPU, got {torch.cuda.device_count()}"
    model_dir = str(args.worker_model_dir)
    out_dir = Path(args.worker_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bs_vid = int(args.worker_batch_size)

    manifest = read_json(str(out_dir / "embed_manifest.json"))
    all_vids = manifest["video_ids"]

    proc = AutoProcessor.from_pretrained(model_dir, padding_side="right")
    model = Qwen3VLModel.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()

    vid_done_path = out_dir / "vid_emb.npy"
    vid_part_path = out_dir / "vid_emb.part.npy"
    if vid_done_path.is_file():
        vid_arr = np.load(vid_done_path)
        print(f"[embed-gpu0] Video embeddings already complete: {vid_arr.shape}", flush=True)
    else:
        completed_list = []
        start_idx = 0
        if vid_part_path.is_file():
            prev = np.load(vid_part_path)
            completed_list.append(prev)
            start_idx = len(prev)
            print(f"[embed-gpu0] Resuming video embeddings at {start_idx}/{len(all_vids)}", flush=True)

        with torch.inference_mode():
            for i in tqdm(range(start_idx, len(all_vids), bs_vid), desc=f"GPU0 {out_dir.name} videos"):
                batch_vids = all_vids[i: i + bs_vid]
                convs, meta = [], []
                for vid in batch_vids:
                    frames = _load_pil_frames(manifest["frames_dir"], vid, n_frames=12, max_side=336)
                    convs.append([
                        {"role": "system", "content": [{"type": "text", "text": DEFAULT_INST}]},
                        {"role": "user", "content": [{"type": "video", "video": frames}]},
                    ])
                    meta.append({"fps": 1.0, "total_num_frames": len(frames), "frames_indices": list(range(len(frames)))})
                inp = proc.apply_chat_template(
                    convs,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={
                        "padding": True,
                        "truncation": True,
                        "max_length": 4096,
                        "videos_kwargs": {"do_sample_frames": False, "video_metadata": meta},
                    },
                )
                inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
                out = model(**inp)
                emb = _pool_last_token(out.last_hidden_state, inp["attention_mask"]).cpu().numpy().astype(np.float32)
                completed_list.append(emb)

                done_cnt = sum(len(x) for x in completed_list)
                if done_cnt % 200 < bs_vid or done_cnt == len(all_vids):
                    np.save(vid_part_path, np.concatenate(completed_list, axis=0))

        vid_arr = np.concatenate(completed_list, axis=0)
        np.save(vid_done_path, vid_arr)
        vid_part_path.unlink(missing_ok=True)

    txt_res = {}
    with torch.inference_mode():
        for key_name, inst in [("caption_default", DEFAULT_INST), ("caption_retr", RETR_INST)]:
            txt_done = out_dir / f"{key_name}.npy"
            if txt_done.is_file():
                txt_res[key_name] = np.load(txt_done)
                continue
            texts = manifest["captions"]
            bs_txt = bs_vid * 6
            chunks = []
            for i in tqdm(range(0, len(texts), bs_txt), desc=f"GPU0 {out_dir.name} {key_name}"):
                btxt = texts[i: i + bs_txt]
                convs = [
                    [
                        {"role": "system", "content": [{"type": "text", "text": inst}]},
                        {"role": "user", "content": [{"type": "text", "text": t}]},
                    ]
                    for t in btxt
                ]
                inp = proc.apply_chat_template(
                    convs,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"padding": True, "truncation": True, "max_length": 1024},
                )
                inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
                out = model(**inp)
                emb = _pool_last_token(out.last_hidden_state, inp["attention_mask"]).cpu().numpy().astype(np.float32)
                chunks.append(emb)
            arr = np.concatenate(chunks, axis=0)
            np.save(txt_done, arr)
            txt_res[key_name] = arr

    merged_npz = out_dir / f"{out_dir.name}_embeddings.npz"
    np.savez(merged_npz, video=vid_arr, **txt_res)
    print(f"[embed-gpu0] Saved merged embeddings -> {merged_npz}", flush=True)


# =============================================================================
# Subprocess Worker 2: LoRA-JEV Router + GRPO Counterfactual Generation on GPU 0
# =============================================================================
def run_phase2_worker(args) -> None:
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from cvr.anet_jev import ClauseCFGRPOTrainer
    from cvr.counterfactual import FRAGILE_TYPES
    from cvr.factory import make_nli
    from cvr.router import JevFormatter, load_router, predict_router
    from cvr.utils import load_config, read_json, set_seed, write_json

    assert torch.cuda.device_count() == 1, f"Expected strictly 1 visible GPU, got {torch.cuda.device_count()}"
    device = torch.device("cuda:0")
    ab_dir = Path(args.worker_out_dir)

    cfg_msrvtt = load_config("outputs/stage2_clip4clip_qwen3vl8b/config.yaml", [])
    cfg_anet = load_config("configs/activitynet.yaml", [])
    set_seed(cfg_msrvtt.seed)

    shortlists = read_json(str(ab_dir / "shortlists_3tiers.json"))

    # 1. MSR-VTT LoRA-JEV 2-slot Router (action + fragile) inference across all 3 tiers
    jev_adapter = str(ROOT / "outputs/stage2_clip4clip_qwen3vl8b/router/best")
    tok_jev, model_jev = load_router(cfg_msrvtt.router.base_model, adapter=jev_adapter, device="cuda:0", train=False)
    fmt_jev = JevFormatter(tok_jev, max_len=cfg_msrvtt.router.max_len)
    st_temp = float(cfg_msrvtt.retriever.stat_temp)
    st_k = int(cfg_msrvtt.retriever.stat_k)

    router_preds_out = {}
    for tier in ALL_TIERS:
        # Use appropriate stat_temp: 1.0 for raw cosine on CLIP4Clip (matching training config), 0.05 for Qwen3-VL-Emb
        t_stat = st_temp if tier == "clip4clip_vit_b32_150m" else 0.05
        router_preds_out[tier] = {}
        for sp in ("dev", "calib", "test"):
            rows_sp = shortlists[tier][sp]
            lp = predict_router(model_jev, fmt_jev, rows_sp, device, batch_size=32, stat_temp=t_stat, stat_k=st_k)
            with model_jev.disable_adapter():
                zp = predict_router(model_jev, fmt_jev, rows_sp, device, batch_size=32, stat_temp=t_stat, stat_k=st_k)
            router_preds_out[tier][sp] = {
                "lora_action": lp["action"].tolist(),
                "lora_fragile": lp["fragile"].tolist(),
                "zs_action": zp["action"].tolist(),
            }
            fb = lp["fragile"].argmax(axis=1)
            for idx, r in enumerate(rows_sp):
                f_pred = FRAGILE_TYPES[int(fb[idx])]
                r["pred_fragile"] = f_pred if f_pred != "none" else "action"
        print(f"[phase2-gpu0] Completed LoRA-JEV & ZS-JEV predictions for {tier}", flush=True)

    write_json(str(ab_dir / "shortlists_3tiers.json"), shortlists)
    write_json(str(ab_dir / "router_preds_3tiers.json"), router_preds_out)

    del model_jev, tok_jev
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Deduplicated Counterfactual Generation (V2 blind ZS, V3 fragile ZS, V4 fragile GRPO)
    hyps_path = ab_dir / "hyps_cache_msrvtt.json"
    if hyps_path.is_file():
        print(f"[phase2-gpu0] Loaded cached counterfactuals from {hyps_path}", flush=True)
        return

    blind_specs = {}
    frag_specs = {}
    for tier in ALL_TIERS:
        for sp in ("dev", "calib", "test"):
            for r in shortlists[tier][sp]:
                qid = r["qid"]
                if sp == "test" and qid not in blind_specs:
                    blind_specs[qid] = {
                        "qid": qid, "text": r["text"], "clauses": [r["text"]],
                        "target_clause_idx": 0, "fragile": "auto",
                    }
                fkey = f"{qid}|{r['pred_fragile']}"
                if fkey not in frag_specs:
                    frag_specs[fkey] = {
                        "qid": qid, "text": r["text"], "clauses": [r["text"]],
                        "target_clause_idx": 0, "fragile": r["pred_fragile"],
                    }

    best_grpo_dir = str(ROOT / "outputs/activitynet_1k_qwen3vl8b/choice1_jev_grpo/clause_grpo_3b/best")
    nli = make_nli(cfg_anet, device="cuda:0")
    trainer = ClauseCFGRPOTrainer(cfg_anet, verifier=None, nli=nli, out_dir=str(ab_dir / "_tmp_grpo"))

    b_keys = list(blind_specs.keys())
    b_rows = [blind_specs[k] for k in b_keys]
    f_keys = list(frag_specs.keys())
    f_rows = [frag_specs[k] for k in f_keys]

    print(f"[phase2-gpu0] Generating V2 blind ZS ({len(b_rows)}) and V3 fragile ZS ({len(f_rows)})...", flush=True)
    v2_raw = trainer.generate_spliced_greedy(b_rows, batch_size=32, disable_lora=True)
    v3_raw = trainer.generate_spliced_greedy(f_rows, batch_size=32, disable_lora=True)

    print(f"[phase2-gpu0] Loading overlap-guarded GRPO 3B adapter -> generating V4 ({len(f_rows)})...", flush=True)
    set_peft_model_state_dict(trainer.model, load_file(os.path.join(best_grpo_dir, "adapter_model.safetensors")))
    v4_raw = trainer.generate_spliced_greedy(f_rows, batch_size=32, disable_lora=False)

    hyps_cache = {
        "v2_blind": {k: _match_punct(r["text"], h) for k, r, h in zip(b_keys, b_rows, v2_raw)},
        "fragile": {
            k: {
                "v3": _match_punct(r["text"], h3),
                "v4": _match_punct(r["text"], h4),
            }
            for k, r, h3, h4 in zip(f_keys, f_rows, v3_raw, v4_raw)
        },
    }
    write_json(str(hyps_path), hyps_cache)
    print(f"[phase2-gpu0] Saved counterfactual cache -> {hyps_path}", flush=True)


# =============================================================================
# Phase 3 Helper: Global Deduplicated VLM Verifier Cache (GPU 0 vLLM)
# =============================================================================
class GlobalMSRVTTVLMCache:
    def __init__(self, cache_jsonl_path: Path):
        from cvr.utils import read_jsonl

        self.path = cache_jsonl_path
        self.yes: dict[tuple[str, str], float] = {}
        self.fc: dict[tuple[str, tuple[str, ...], str], float] = {}
        if self.path.is_file():
            for row in read_jsonl(str(self.path)):
                if row["kind"] == "yes":
                    self.yes[(row["q"], row["v"])] = float(row["val"])
                elif row["kind"] == "fc":
                    self.fc[(row["q"], tuple(row["h"]), row["v"])] = float(row["val"])
        print(f"[vlm-cache] Loaded {len(self.yes)} Yes/No and {len(self.fc)} FC entries from {self.path.name}", flush=True)

    async def score_missing(self, cfg_vlm, yes_needed: set[tuple[str, str]],
                            fc_needed: set[tuple[str, tuple[str, ...], str]]) -> None:
        from cvr.factory import make_verifier
        from cvr.utils import gather_progress

        miss_yes = sorted([x for x in yes_needed if x not in self.yes], key=lambda x: x[1])
        miss_fc = sorted([x for x in fc_needed if x not in self.fc], key=lambda x: x[2])
        print(
            f"[vlm-cache] Needed: Yes/No {len(miss_yes)}/{len(yes_needed)} uncached | "
            f"FC {len(miss_fc)}/{len(fc_needed)} uncached",
            flush=True,
        )
        if not miss_yes and not miss_fc:
            return

        verifier = make_verifier(cfg_vlm)
        verifier.cache_size = 2500
        self.path.parent.mkdir(parents=True, exist_ok=True)

        async with verifier.client:
            for start in range(0, len(miss_yes), 2000):
                batch = miss_yes[start: start + 2000]
                vals = await gather_progress(
                    [verifier.yes_log_odds(q, v) for q, v in batch],
                    f"GPU0 msrvtt yes/no {start + 1}-{min(start + 2000, len(miss_yes))}/{len(miss_yes)}",
                )
                with self.path.open("a", encoding="utf-8") as f:
                    for (q, v), val in zip(batch, vals):
                        fval = float(val)
                        self.yes[(q, v)] = fval
                        f.write(json.dumps({"kind": "yes", "q": q, "v": v, "val": fval}, ensure_ascii=False) + "\n")

            for start in range(0, len(miss_fc), 1500):
                batch = miss_fc[start: start + 1500]
                vals = await gather_progress(
                    [verifier.forced_choice(q, list(h), v, n_perm=cfg_vlm.vlm.n_perm, seed=cfg_vlm.seed) for q, h, v in batch],
                    f"GPU0 msrvtt fc {start + 1}-{min(start + 1500, len(miss_fc))}/{len(miss_fc)}",
                )
                with self.path.open("a", encoding="utf-8") as f:
                    for (q, h, v), val in zip(batch, vals):
                        fval = float(val)
                        self.fc[(q, h, v)] = fval
                        f.write(json.dumps({"kind": "fc", "q": q, "h": list(h), "v": v, "val": fval}, ensure_ascii=False) + "\n")


def _build_shortlist_from_sim(sim_mat, queries: list[dict], gallery_ids: list[str], topk: int = 16):
    import numpy as np
    from cvr.metrics import retrieval_metrics
    from cvr.retriever import rank_topk

    gid_map = {g: i for i, g in enumerate(gallery_ids)}
    rks = []
    for qi, q in enumerate(queries):
        order = np.argsort(-sim_mat[qi], kind="stable")
        gi = gid_map[q["video_id"]]
        rks.append(int(np.flatnonzero(order == gi)[0]) + 1)
    arr = np.asarray(rks)
    summary = {
        **retrieval_metrics(arr),
        "R@16_top_k_ceiling": float(100.0 * np.mean(arr <= topk)),
    }
    rows = rank_topk(sim_mat, queries, gallery_ids, topk)
    return rows, summary


def _train_msrvtt_mlp_router(train_rows: list[dict], dev_rows: list[dict], stat_temp: float, stat_k: int, seed: int = 42):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from cvr.retriever import score_stats
    from cvr.router import ACTIONS, action_classification

    def _feat(rows: list[dict]) -> np.ndarray:
        out = []
        for r in rows:
            st = score_stats(r["scores"], temp=stat_temp, k=stat_k)
            top5 = (st["topk"] + [0.0] * 5)[:5]
            out.append([
                *top5,
                st["margin"],
                st["entropy"],
                st["p_top1"],
                len(r["text"].split()) / 25.0,
            ])
        return np.asarray(out, dtype=np.float32)

    torch.manual_seed(seed)
    x_tr = _feat(train_rows)
    x_dv = _feat(dev_rows)
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    ya_tr = np.asarray([ACTIONS.index(r["label_action"]) for r in train_rows], dtype=np.int64)
    ya_dv = np.asarray([ACTIONS.index(r["label_action"]) for r in dev_rows], dtype=np.int64)

    counts = np.bincount(ya_tr, minlength=len(ACTIONS)).astype(np.float64)
    w = np.sqrt(counts.sum() / (len(ACTIONS) * np.maximum(counts, 1.0)))
    w_t = torch.tensor(w / w.mean(), dtype=torch.float32)

    net = nn.Sequential(
        nn.Linear(x_tr.shape[1], 64),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(64, 32),
        nn.GELU(),
        nn.Linear(32, len(ACTIONS)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    xt = torch.tensor((x_tr - mu) / sd)
    yt = torch.tensor(ya_tr, dtype=torch.long)
    xd = torch.tensor((x_dv - mu) / sd)

    best_f1, best_state = -1.0, None
    for _ in range(120):
        net.train()
        opt.zero_grad()
        loss = F.cross_entropy(net(xt), yt, weight=w_t)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            lg = net(xd).numpy()
        m = action_classification(lg, ya_dv)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()

    def _predict(rows: list[dict]) -> np.ndarray:
        x = (_feat(rows) - mu) / sd
        with torch.no_grad():
            return net(torch.tensor(x)).numpy()

    return _predict


def _write_summary_markdown(tier_results: dict, md_path: Path) -> None:
    def _g(tier: str, stage: str, mode: str, metric: str = "R@1") -> float:
        va = tier_results[tier]["verification_ablation"]
        if stage == "V0_coarse":
            return float(va["V0_coarse"][metric])
        return float(va[stage][mode]["new"][metric])

    def _hfr(tier: str, stage: str, mode: str) -> float:
        return float(tier_results[tier]["verification_ablation"][stage][mode]["flips"]["HFR"])

    t1, t2, t3 = ALL_TIERS
    c1 = tier_results[t1]["verification_ablation"]["V0_coarse"]
    c2 = tier_results[t2]["verification_ablation"]["V0_coarse"]
    c3 = tier_results[t3]["verification_ablation"]["V0_coarse"]

    lines = [
        "# MSR-VTT 1K-A（1,000 × 1,000）三档检索骨干网络消融报告（`150M → 2B → 8B`，单卡 GPU 0）",
        "",
        "## 一、 实验设置与零泄漏协议",
        "",
        "- **评测基准**：标准 **MSR-VTT 1K-A JSFusion** 测试集（1,000 条查询 × 1,000 个候选视频）。",
        "- **硬件与隔离**：全程严格绑定 **GPU 0（单卡 RTX 4090 24 GB）**，分阶段子进程隔离执行特征提取、路由与反事实生成及 `Qwen3-VL-8B-Instruct-FP8` vLLM 多选核验。",
        "- **三档检索骨干阶梯**：",
        "  1. **Tier 1 (`150M`)**：`CLIP4Clip (ViT-B/32)`（零样本基线 `39.60%`）",
        "  2. **Tier 2 (`2B`)**：`Qwen/Qwen3-VL-Embedding-2B`（零样本 12 帧提取）",
        "  3. **Tier 3 (`8B`)**：`Qwen/Qwen3-VL-Embedding-8B`（零样本 12 帧提取）",
        "- **无泄漏开发/校准划分**：采用与测试集完全不相交且路由训练未见过的 `Gallery-8`（`queries_train[8000:9000]` 对应 1,000 个训练视频，同为 `1,000 × 1,000` 图库规模），前 500 条为 `dev`（冻结融合超参），后 500 条为 `calib`（拟合温度缩放与 `CRC / NP-CRC` 风险阈值）。",
        "",
        "---",
        "",
        "## 二、 一阶段粗排骨干规模对比（MSR-VTT 1K-A，`n = 1,000`）",
        "",
        "| 检索骨干网络 | 参数量 | `R@1` (%) | `R@5` (%) | `R@10` (%) | `MdR` | `MnR` | **`R@16` 候选池上限** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| `CLIP4Clip (ViT-B/32)` | ~150M | {c1['R@1']:.2f} | {c1['R@5']:.2f} | {c1['R@10']:.2f} | {c1['MdR']:.1f} | {c1['MnR']:.2f} | **{c1['R@16_top_k_ceiling']:.2f}%** |",
        f"| `Qwen3-VL-Embedding-2B` | 2B | **{c2['R@1']:.2f}** | **{c2['R@5']:.2f}** | **{c2['R@10']:.2f}** | {c2['MdR']:.1f} | {c2['MnR']:.2f} | **{c2['R@16_top_k_ceiling']:.2f}%** |",
        f"| `Qwen3-VL-Embedding-8B` | 8B | **{c3['R@1']:.2f}** | **{c3['R@5']:.2f}** | **{c3['R@10']:.2f}** | {c3['MdR']:.1f} | {c3['MnR']:.2f} | **{c3['R@16_top_k_ceiling']:.2f}%** |",
        "",
        "---",
        "",
        "## 三、 三档骨干 × 六种核验策略完整消融表（保边幅校准融合，`dev` 冻结）",
        "",
        "| 核验策略 (`n = 1,000`) | `150M` (`CLIP4Clip`)<br>`R@1` / `R@5` (HFR) | `2B` (`Qwen3-VL-Emb-2B`)<br>`R@1` / `R@5` (HFR) | `8B` (`Qwen3-VL-Emb-8B`)<br>`R@1` / `R@5` (HFR) |",
        "|---|---:|---:|---:|",
        f"| **V0: 一阶段粗排 (`Coarse`)** | {c1['R@1']:.2f}% / {c1['R@5']:.2f}% (0.00%) | {c2['R@1']:.2f}% / {c2['R@5']:.2f}% (0.00%) | {c3['R@1']:.2f}% / {c3['R@5']:.2f}% (0.00%) |",
    ]
    for stg, label in [
        ("V1_yesno_top16", "**V1: 朴素 Yes/No (`Top-16`)**"),
        ("V2_zeroshot_3b_blind_cf", "**V2: 免训练 3B 盲改反事实**"),
        ("V3_zeroshot_3b_plus_jev_fragile", "**V3: 免训练 3B + `LoRA-JEV` 脆弱点**"),
        ("V4_grpo_3b_plus_jev_fragile", "**V4: `GRPO` 3B + `LoRA-JEV` 脆弱点**"),
        ("V5_calibrated_light_plus_grpo_cf", "**V5: 联合校准 (`Light + GRPO`)**"),
    ]:
        cells = []
        for t in ALL_TIERS:
            r1 = _g(t, stg, "preserve_margin_log_odds", "R@1")
            r5 = _g(t, stg, "preserve_margin_log_odds", "R@5")
            hf = _hfr(t, stg, "preserve_margin_log_odds")
            cells.append(f"{r1:.2f}% / {r5:.2f}% ({hf:.2f}%)")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend([
        "",
        "### 纯 VLM 重排（`β = 1.0`）下的有害翻转率 (`HFR`) 与 `GRPO` 对比",
        "",
        "| 骨干规模 | 纯 Yes/No `R@1` (`HFR`) | 免训练盲改 V2 `R@1` (`HFR`) | `GRPO` V4 `R@1` (`HFR`) | 标准混合 `β=0.7` (`V2 → V4`) |",
        "|---|---:|---:|---:|---:|",
    ])
    for t, tlabel in zip(ALL_TIERS, ["`150M CLIP4Clip`", "`2B Qwen3-VL-Emb`", "`8B Qwen3-VL-Emb`"]):
        y10, yhf = _g(t, "V1_yesno_top16", "pure_vlm_beta10"), _hfr(t, "V1_yesno_top16", "pure_vlm_beta10")
        v2_10, v2hf = _g(t, "V2_zeroshot_3b_blind_cf", "pure_vlm_beta10"), _hfr(t, "V2_zeroshot_3b_blind_cf", "pure_vlm_beta10")
        v4_10, v4hf = _g(t, "V4_grpo_3b_plus_jev_fragile", "pure_vlm_beta10"), _hfr(t, "V4_grpo_3b_plus_jev_fragile", "pure_vlm_beta10")
        v2_07 = _g(t, "V2_zeroshot_3b_blind_cf", "prob_beta07")
        v4_07 = _g(t, "V4_grpo_3b_plus_jev_fragile", "prob_beta07")
        lines.append(f"| {tlabel} | {y10:.2f}% ({yhf:.2f}%) | {v2_10:.2f}% ({v2hf:.2f}%) | **{v4_10:.2f}%** ({v4hf:.2f}%) | {v2_07:.2f}% → **{v4_07:.2f}%** |")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embed_worker", action="store_true")
    ap.add_argument("--phase2_worker", action="store_true")
    ap.add_argument("--worker_model_dir", default="")
    ap.add_argument("--worker_out_dir", default="")
    ap.add_argument("--worker_batch_size", type=int, default=8)
    ap.add_argument("--gpu_index", type=int, default=0)
    ap.add_argument("--vlm_port", type=int, default=8028)
    ap.add_argument("--autostart_vlm", action="store_true")
    args = ap.parse_args()

    if args.embed_worker:
        run_embed_worker(args)
        return
    if args.phase2_worker:
        run_phase2_worker(args)
        return

    gpu0_uuid = _get_gpu_uuid(args.gpu_index)
    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(k, None)
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    child_env = _clean_gpu_env(gpu0_uuid)
    os.environ.update(child_env)
    print(f"[stage19] Strictly pinned to GPU {args.gpu_index} ({gpu0_uuid})", flush=True)

    import numpy as np
    from cvr.utils import load_config, read_json, read_jsonl, set_seed, write_json
    from temp.run_activitynet_pilot import _start_vlm_server, _wait_vlm_ready

    cfg = load_config("outputs/stage2_clip4clip_qwen3vl8b/config.yaml", [
        f"vlm.base_url=http://127.0.0.1:{args.vlm_port}/v1",
        "vlm.model=/media/omnisky/11D1C4300244251B1/xlm/model/Qwen3-VL-8B-Instruct-FP8",
    ])
    set_seed(cfg.seed)

    ab_dir = ROOT / "outputs/msrvtt_backbone_ablation_1k"
    ab_dir.mkdir(parents=True, exist_ok=True)

    # Prepare Gallery-8 holdout (500 dev + 500 calib, 1,000 x 1,000) and MSR-VTT 1K-A test (1,000 x 1,000)
    q_train_all = read_jsonl(str(ROOT / "data/msrvtt/queries_train.jsonl"))
    v_all = read_jsonl(str(ROOT / "data/msrvtt/videos.jsonl"))
    v_train_all = [v["video_id"] for v in v_all if v["split"] == "train"]
    v_test_all = [v["video_id"] for v in v_all if v["split"] == "test"]
    q_test_all = read_jsonl(str(ROOT / "data/msrvtt/queries_test.jsonl"))

    g8_queries = []
    for idx in range(8000, 9000):
        q = dict(q_train_all[idx])
        q["split"] = "dev" if idx < 8500 else "calib"
        g8_queries.append(q)
    g8_vids = v_train_all[8000:9000]

    # Maintain ordered test gallery matching queries_test or videos.jsonl test split
    test_vids = sorted(set(v_test_all))
    all_vids_to_encode = g8_vids + test_vids
    all_queries_to_encode = g8_queries + q_test_all
    all_captions = [q["text"] for q in all_queries_to_encode]

    # =========================================================================
    # PHASE 1: Single-GPU (GPU 0) Embedding Extraction & 3-Tier Shortlists
    # =========================================================================
    for tag, mdir, bsz in EMBED_BACKBONES:
        tag_dir = ab_dir / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        merged_npz = tag_dir / f"{tag}_embeddings.npz"
        if not merged_npz.is_file():
            write_json(str(tag_dir / "embed_manifest.json"), {
                "frames_dir": str(ROOT / "data/msrvtt/frames"),
                "video_ids": all_vids_to_encode,
                "captions": all_captions,
            })
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--embed_worker",
                "--worker_model_dir", str(mdir),
                "--worker_out_dir", str(tag_dir),
                "--worker_batch_size", str(bsz),
            ]
            print(f"[Phase 1] Launching GPU 0 embedding subprocess for {tag}...", flush=True)
            rc = subprocess.call(cmd, cwd=str(ROOT), env=child_env)
            if rc != 0:
                raise RuntimeError(f"[Phase 1] Embedding worker for {tag} failed with code {rc}")
        else:
            print(f"[Phase 1] Found complete embeddings for {tag}: {merged_npz}", flush=True)

    shortlists_path = ab_dir / "shortlists_3tiers.json"
    coarse_ablations = {}
    if not shortlists_path.is_file():
        shortlists = {}
        k_top = int(cfg.retriever.topk)

        # Tier 1: 150M CLIP4Clip (Gallery 8 from clip4clip_train_sim.npy + test from retrieval/test.jsonl)
        sim_9k = np.load(str(ROOT / "outputs/stage2_clip4clip_qwen3vl8b/clip4clip_train_sim.npy"), mmap_mode="r")
        sim_g8_150m = np.array(sim_9k[8000:9000, 8000:9000], dtype=np.float32)
        g8_rows_150m, _ = _build_shortlist_from_sim(sim_g8_150m, g8_queries, g8_vids, topk=k_top)
        for r, q in zip(g8_rows_150m, g8_queries):
            r["split"] = q["split"]
        test_rows_150m = read_jsonl(str(ROOT / "outputs/stage2_clip4clip_qwen3vl8b/retrieval/test.jsonl"))
        shortlists["clip4clip_vit_b32_150m"] = {
            "dev": [r for r in g8_rows_150m if r["split"] == "dev"],
            "calib": [r for r in g8_rows_150m if r["split"] == "calib"],
            "test": test_rows_150m,
        }

        # Tiers 2 & 3: 2B and 8B Qwen3-VL-Embedding
        for tag, _, _ in EMBED_BACKBONES:
            _npz = np.load(ab_dir / tag / f"{tag}_embeddings.npz")
            emb = {k: _npz[k] for k in _npz.files}
            g8_v_emb = emb["video"][:1000]
            ts_v_emb = emb["video"][1000:]

            dev_modes = {}
            for mname, q_arr in [
                ("caption_default", emb["caption_default"][:500]),
                ("caption_retr", emb["caption_retr"][:500]),
                ("caption_ensemble", (emb["caption_default"][:500] + emb["caption_retr"][:500]) / np.linalg.norm(
                    emb["caption_default"][:500] + emb["caption_retr"][:500], axis=-1, keepdims=True
                )),
            ]:
                _, dev_modes[mname] = _build_shortlist_from_sim(q_arr @ g8_v_emb.T, g8_queries[:500], g8_vids, topk=k_top)
            best_mode = max(dev_modes.keys(), key=lambda m: (dev_modes[m]["R@1"], dev_modes[m]["R@16_top_k_ceiling"]))

            def _pick_q(slc):
                if best_mode == "caption_default":
                    return emb["caption_default"][slc]
                if best_mode == "caption_retr":
                    return emb["caption_retr"][slc]
                s = emb["caption_default"][slc] + emb["caption_retr"][slc]
                return s / (np.linalg.norm(s, axis=-1, keepdims=True) + 1e-12)

            g8_rows, _ = _build_shortlist_from_sim(_pick_q(slice(0, 1000)) @ g8_v_emb.T, g8_queries, g8_vids, topk=k_top)
            for r, q in zip(g8_rows, g8_queries):
                r["split"] = q["split"]

            ts_modes = {}
            for mname, q_arr in [
                ("caption_default", emb["caption_default"][1000:]),
                ("caption_retr", emb["caption_retr"][1000:]),
                ("caption_ensemble", (emb["caption_default"][1000:] + emb["caption_retr"][1000:]) / np.linalg.norm(
                    emb["caption_default"][1000:] + emb["caption_retr"][1000:], axis=-1, keepdims=True
                )),
            ]:
                _, ts_modes[mname] = _build_shortlist_from_sim(q_arr @ ts_v_emb.T, q_test_all, test_vids, topk=k_top)
            ts_rows, _ = _build_shortlist_from_sim(_pick_q(slice(1000, 2000)) @ ts_v_emb.T, q_test_all, test_vids, topk=k_top)

            shortlists[tag] = {
                "dev": [r for r in g8_rows if r["split"] == "dev"],
                "calib": [r for r in g8_rows if r["split"] == "calib"],
                "test": ts_rows,
            }
            coarse_ablations[tag] = {"selected_on_dev": best_mode, "dev_modes": dev_modes, "test_modes": ts_modes}
            write_json(str(ab_dir / tag / "coarse_metrics.json"), coarse_ablations[tag])
            print(f"[Phase 1] {tag} MSR-VTT 1K-A Coarse ({best_mode}): {ts_modes[best_mode]}", flush=True)

        write_json(str(shortlists_path), shortlists)
    else:
        for tag, _, _ in EMBED_BACKBONES:
            coarse_ablations[tag] = read_json(str(ab_dir / tag / "coarse_metrics.json"))

    # =========================================================================
    # PHASE 2: Subprocess on GPU 0 for LoRA-JEV + GRPO Counterfactuals
    # =========================================================================
    if not (ab_dir / "hyps_cache_msrvtt.json").is_file() or not (ab_dir / "router_preds_3tiers.json").is_file():
        cmd_p2 = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--phase2_worker",
            "--worker_out_dir", str(ab_dir),
        ]
        print("[Phase 2] Launching GPU 0 router + GRPO counterfactual subprocess...", flush=True)
        rc = subprocess.call(cmd_p2, cwd=str(ROOT), env=child_env)
        if rc != 0:
            raise RuntimeError(f"[Phase 2] Worker failed with exit code {rc}")

    shortlists = read_json(str(shortlists_path))
    router_preds = read_json(str(ab_dir / "router_preds_3tiers.json"))
    hyps_cache = read_json(str(ab_dir / "hyps_cache_msrvtt.json"))

    # =========================================================================
    # PHASE 3: Deduplicated VLM Verification on GPU 0 (Qwen3-VL-8B-FP8)
    # =========================================================================
    vlm_cache = GlobalMSRVTTVLMCache(ab_dir / "global_vlm_cache_msrvtt.jsonl")
    yes_needed: set[tuple[str, str]] = set()
    fc_needed: set[tuple[str, tuple[str, ...], str]] = set()
    k_deep = int(cfg.rerank.k_deep)

    for tier in ALL_TIERS:
        for sp in ("dev", "calib", "test"):
            for r in shortlists[tier][sp]:
                qtext = r["text"]
                fkey = f"{r['qid']}|{r['pred_fragile']}"
                h_v3 = hyps_cache["fragile"][fkey]["v3"]
                h_v4 = hyps_cache["fragile"][fkey]["v4"]
                h_v2 = hyps_cache["v2_blind"].get(r["qid"], []) if sp == "test" else []
                for vid in r["cands"][:k_deep]:
                    yes_needed.add((qtext, vid))
                    if h_v4:
                        fc_needed.add((qtext, tuple(h_v4), vid))
                    if sp == "test":
                        if h_v2:
                            fc_needed.add((qtext, tuple(h_v2), vid))
                        if h_v3:
                            fc_needed.add((qtext, tuple(h_v3), vid))

    need_vlm = any(x not in vlm_cache.yes for x in yes_needed) or any(x not in vlm_cache.fc for x in fc_needed)
    vlm_proc, vlm_log = None, None
    try:
        if args.autostart_vlm and need_vlm:
            print(f"[Phase 3] Starting vLLM Qwen3-VL-8B-FP8 on GPU {args.gpu_index} (port {args.vlm_port})...", flush=True)
            vlm_proc, vlm_log = _start_vlm_server(cfg.vlm.model, args.vlm_port, str(ab_dir / "vlm_server_gpu0.log"), gpu_index=args.gpu_index)
            _wait_vlm_ready(vlm_proc, args.vlm_port)
        asyncio.run(vlm_cache.score_missing(cfg, yes_needed, fc_needed))
    finally:
        if vlm_proc is not None:
            vlm_proc.terminate()
            try:
                vlm_proc.wait(timeout=15)
            except Exception:
                vlm_proc.kill()
        if vlm_log is not None:
            vlm_log.close()

    # =========================================================================
    # PHASE 4: Leak-Free Calibration, Routing Pareto, NP-CRC & Summary Report
    # =========================================================================
    from cvr.anet_jev import minmax_1d, rank_of_gt, score_deep_candidates
    from cvr.calibration import fit_temperature
    from cvr.metrics import retrieval_metrics, summarize_ranks
    from cvr.rerank import new_gt_rank, rerank_topk
    from cvr.router import ACTIONS
    from cvr.utils import softmax_np

    spec16 = importlib.util.spec_from_file_location("stage16", ROOT / "scripts/16_train_anet_jev_and_grpo.py")
    s16 = importlib.util.module_from_spec(spec16)
    sys.modules["stage16"] = s16
    spec16.loader.exec_module(s16)
    def _logit_clip(probs, lo: float = -8.0, hi: float = 8.0) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        return np.clip(np.log(p / (1.0 - p)), lo, hi)

    def _populate_scores(rows_sp: list[dict], is_test: bool) -> None:
        for r in rows_sp:
            qtext = r["text"]
            fkey = f"{r['qid']}|{r['pred_fragile']}"
            h3 = hyps_cache["fragile"][fkey]["v3"]
            h4 = hyps_cache["fragile"][fkey]["v4"]
            h2 = hyps_cache["v2_blind"].get(r["qid"], []) if is_test else []
            ylo = [vlm_cache.yes[(qtext, v)] for v in r["cands"][:k_deep]]
            yp = [float(1.0 / (1.0 + math.exp(-max(min(x, 60.0), -60.0)))) for x in ylo]
            r["yes_log_odds"] = ylo
            r["light_scores"] = yp
            r["h_v4"] = h4
            r["v4_fc_scores"] = [
                vlm_cache.fc[(qtext, tuple(h4), v)] if h4 else yp[j]
                for j, v in enumerate(r["cands"][:k_deep])
            ]
            if is_test:
                r["h_v2"] = h2
                r["h_v3"] = h3
                r["v2_fc_scores"] = [
                    vlm_cache.fc[(qtext, tuple(h2), v)] if h2 else yp[j]
                    for j, v in enumerate(r["cands"][:k_deep])
                ]
                r["v3_fc_scores"] = [
                    vlm_cache.fc[(qtext, tuple(h3), v)] if h3 else yp[j]
                    for j, v in enumerate(r["cands"][:k_deep])
                ]

    router_train_150m = [
        r for r in read_jsonl(str(ROOT / "outputs/stage2_clip4clip_qwen3vl8b/router_data/router_data.jsonl"))
        if r.get("split") == "train"
    ]

    tier_results = {}
    for tier in ALL_TIERS:
        dev_r = shortlists[tier]["dev"]
        cal_r = shortlists[tier]["calib"]
        tst_r = shortlists[tier]["test"]
        _populate_scores(dev_r, is_test=False)
        _populate_scores(cal_r, is_test=False)
        _populate_scores(tst_r, is_test=True)

        # Compute exact 3-path oracle action labels on dev & calib for this backbone
        for r in dev_r + cal_r:
            rk_acc = int(r["gt_rank"])
            rk_lgt = rank_of_gt(r["gt"], s16.score_light_candidates(r, cfg.rerank.k_light, cfg.rerank.beta), rk_acc)
            rk_dep = rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=0.75, use_light_evidence=False), rk_acc)
            if rk_acc == 1:
                r["label_action"] = "accept"
            elif rk_lgt == 1:
                r["label_action"] = "light"
            elif rk_dep == 1:
                r["label_action"] = "deep"
            else:
                br = min(rk_acc, rk_lgt, rk_dep)
                r["label_action"] = "accept" if rk_acc == br else ("light" if rk_lgt == br else "deep")

        # 1) Tune minmax fusion on dev (n=500)
        best_dir_cfg = (-1.0, 0.7)
        for b in [0.25, 0.35, 0.45, 0.55, 0.70, 0.80, 0.85, 0.95]:
            hits = [
                rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=b, gamma_yes=0.0, use_light_evidence=False), r["gt_rank"]) == 1
                for r in dev_r
            ]
            if float(np.mean(hits)) > best_dir_cfg[0]:
                best_dir_cfg = (float(np.mean(hits)), b)

        best_jnt_cfg = (-1.0, 0.7, 0.3)
        for b in [0.30, 0.40, 0.50, 0.65, 0.75, 0.85, 0.90]:
            for g in [0.0, 0.20, 0.35, 0.50]:
                hits = [
                    rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=b, gamma_yes=g, use_light_evidence=True), r["gt_rank"]) == 1
                    for r in dev_r
                ]
                if float(np.mean(hits)) > best_jnt_cfg[0]:
                    best_jnt_cfg = (float(np.mean(hits)), b, g)

        # 2) Tune margin-preserving raw-cosine + clipped log-odds strictly on dev (n=500)
        # Include both [0.08..2.0] (for logit-scaled CLIP4Clip ~25-30) and [5.0..40.0] (for unit cosine ~0.4-0.6)
        wc_grid = [0.08, 0.12, 0.18, 0.25, 0.35, 0.50, 0.75, 1.0, 1.5, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0]
        best_pm_dir = (-1.0, 16.0, 0.35)
        for wc in wc_grid:
            for wf in [0.15, 0.20, 0.35, 0.50, 0.70, 1.0]:
                hits = [
                    r["cands"][int(np.argmax(wc * np.asarray(r["scores"][:k_deep]) + wf * _logit_clip(r["v4_fc_scores"][:k_deep])))] == r["gt"]
                    for r in dev_r
                ]
                if float(np.mean(hits)) > best_pm_dir[0]:
                    best_pm_dir = (float(np.mean(hits)), wc, wf)

        best_pm_jnt = (-1.0, 16.0, 0.35, 0.20)
        for wc in wc_grid:
            for wf in [0.15, 0.20, 0.35, 0.50, 0.70, 1.0]:
                for wy in [0.10, 0.15, 0.25, 0.35, 0.45]:
                    hits = [
                        r["cands"][int(np.argmax(
                            wc * np.asarray(r["scores"][:k_deep])
                            + wf * _logit_clip(r["v4_fc_scores"][:k_deep])
                            + wy * np.clip(np.asarray(r["yes_log_odds"][:k_deep], dtype=np.float64), -8.0, 8.0)
                        ))] == r["gt"]
                        for r in dev_r
                    ]
                    if float(np.mean(hits)) > best_pm_jnt[0]:
                        best_pm_jnt = (float(np.mean(hits)), wc, wf, wy)

        dbeta = best_dir_cfg[1]
        jbeta, jgamma = best_jnt_cfg[1], best_jnt_cfg[2]
        pm_wc_d, pm_wf_d = best_pm_dir[1], best_pm_dir[2]
        pm_wc_j, pm_wf_j, pm_wy_j = best_pm_jnt[1], best_pm_jnt[2], best_pm_jnt[3]

        fusion_cfg = {
            "direct_beta": dbeta,
            "direct_dev_r1": 100.0 * best_dir_cfg[0],
            "joint_beta": jbeta,
            "joint_gamma_yes": jgamma,
            "joint_dev_r1": 100.0 * best_jnt_cfg[0],
            "preserve_margin_direct_weights": {"w_coarse": pm_wc_d, "w_fc": pm_wf_d},
            "preserve_margin_direct_dev_r1": 100.0 * best_pm_dir[0],
            "preserve_margin_joint_weights": {"w_coarse": pm_wc_j, "w_fc": pm_wf_j, "w_yes": pm_wy_j},
            "preserve_margin_joint_dev_r1": 100.0 * best_pm_jnt[0],
        }

        from cvr.metrics import retrieval_metrics
        base_ranks = [int(r["gt_rank"]) for r in tst_r]
        coarse_sum = {
            **retrieval_metrics(base_ranks),
            "R@16_top_k_ceiling": float(100.0 * np.mean([rk <= k_deep for rk in base_ranks])),
        }

        def _pm_rank(r: dict, sc_arr: np.ndarray) -> int:
            order = np.argsort(-sc_arr, kind="stable")
            ranked = [r["cands"][i] for i in order] + list(r["cands"][k_deep:])
            return rank_of_gt(r["gt"], ranked, r["gt_rank"])

        def _eval_v(fc_key: str, h_key: str, use_joint: bool = False):
            fc_l = [r[fc_key] for r in tst_r]
            h_l = [r[h_key] for r in tst_r]
            r07 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], sc, 0.7)) for r, sc in zip(tst_r, fc_l)]
            r10 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], sc, 1.0)) for r, sc in zip(tst_r, fc_l)]
            if use_joint:
                rcal = [
                    rank_of_gt(r["gt"], score_deep_candidates(r, sc, k_deep, beta=jbeta, gamma_yes=jgamma, use_light_evidence=True), r["gt_rank"])
                    for r, sc in zip(tst_r, fc_l)
                ]
                rpm = [
                    _pm_rank(
                        r,
                        pm_wc_j * np.asarray(r["scores"][:k_deep])
                        + pm_wf_j * _logit_clip(sc[:k_deep])
                        + pm_wy_j * np.clip(np.asarray(r["yes_log_odds"][:k_deep], dtype=np.float64), -8.0, 8.0),
                    )
                    for r, sc in zip(tst_r, fc_l)
                ]
                cpq = 16.0 + sum((cfg.vlm.n_perm if h else 0) * len(r["cands"][:k_deep]) for r, h in zip(tst_r, h_l)) / len(tst_r)
            else:
                rcal = [
                    rank_of_gt(r["gt"], score_deep_candidates(r, sc, k_deep, beta=dbeta, gamma_yes=0.0, use_light_evidence=False), r["gt_rank"])
                    for r, sc in zip(tst_r, fc_l)
                ]
                rpm = [
                    _pm_rank(r, pm_wc_d * np.asarray(r["scores"][:k_deep]) + pm_wf_d * _logit_clip(sc[:k_deep]))
                    for r, sc in zip(tst_r, fc_l)
                ]
                cpq = sum((cfg.vlm.n_perm if h else 1) * len(r["cands"][:k_deep]) for r, h in zip(tst_r, h_l)) / len(tst_r)
            return {
                "valid_cf_pct": float(100.0 * np.mean([len(h) > 0 for h in h_l])),
                "calls_per_query": round(cpq, 2),
                "prob_beta07": summarize_ranks(base_ranks, r07),
                "pure_vlm_beta10": summarize_ranks(base_ranks, r10),
                "calibrated_log_odds": summarize_ranks(base_ranks, rcal),
                "preserve_margin_log_odds": summarize_ranks(base_ranks, rpm),
                "_cal": rcal,
                "_pm": rpm,
                "_p07": r07,
                "_p10": r10,
            }

        ry_07 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["light_scores"], 0.7)) for r in tst_r]
        ry_10 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["yes_log_odds"], 1.0)) for r in tst_r]
        ry_cal = [
            rank_of_gt(
                r["gt"],
                [r["cands"][i] for i in np.argsort(-(dbeta * minmax_1d(r["yes_log_odds"][:k_deep]) + (1.0 - dbeta) * minmax_1d(r["scores"][:k_deep])), kind="stable")] + list(r["cands"][k_deep:]),
                r["gt_rank"],
            )
            for r in tst_r
        ]
        ry_pm = [
            _pm_rank(
                r,
                pm_wc_d * np.asarray(r["scores"][:k_deep])
                + pm_wf_d * np.clip(np.asarray(r["yes_log_odds"][:k_deep], dtype=np.float64), -8.0, 8.0),
            )
            for r in tst_r
        ]

        v2 = _eval_v("v2_fc_scores", "h_v2", False)
        v3 = _eval_v("v3_fc_scores", "h_v3", False)
        v4 = _eval_v("v4_fc_scores", "h_v4", False)
        v5 = _eval_v("v4_fc_scores", "h_v4", True)

        verif_ab = {
            "V0_coarse": coarse_sum,
            "V1_yesno_top16": {
                "calls_per_query": 16.0,
                "prob_beta07": summarize_ranks(base_ranks, ry_07),
                "pure_vlm_beta10": summarize_ranks(base_ranks, ry_10),
                "calibrated_log_odds": summarize_ranks(base_ranks, ry_cal),
                "preserve_margin_log_odds": summarize_ranks(base_ranks, ry_pm),
            },
            "V2_zeroshot_3b_blind_cf": {k: v for k, v in v2.items() if not k.startswith("_")},
            "V3_zeroshot_3b_plus_jev_fragile": {k: v for k, v in v3.items() if not k.startswith("_")},
            "V4_grpo_3b_plus_jev_fragile": {k: v for k, v in v4.items() if not k.startswith("_")},
            "V5_calibrated_light_plus_grpo_cf": {k: v for k, v in v5.items() if not k.startswith("_")},
            "bootstrap_significance": {
                "V4_vs_V0_pm": s16.paired_bootstrap_r1(np.asarray(v4["_pm"]) == 1, np.asarray(base_ranks) == 1),
                "V5_vs_V0_pm": s16.paired_bootstrap_r1(np.asarray(v5["_pm"]) == 1, np.asarray(base_ranks) == 1),
                "V4_vs_V1_pm": s16.paired_bootstrap_r1(np.asarray(v4["_pm"]) == 1, np.asarray(ry_pm) == 1),
                "V5_vs_V1_pm": s16.paired_bootstrap_r1(np.asarray(v5["_pm"]) == 1, np.asarray(ry_pm) == 1),
                "V4_vs_V2_pm": s16.paired_bootstrap_r1(np.asarray(v4["_pm"]) == 1, np.asarray(v2["_pm"]) == 1),
                "V5_vs_V2_pm": s16.paired_bootstrap_r1(np.asarray(v5["_pm"]) == 1, np.asarray(v2["_pm"]) == 1),
                "V4_vs_V3_pm": s16.paired_bootstrap_r1(np.asarray(v4["_pm"]) == 1, np.asarray(v3["_pm"]) == 1),
                "V4_vs_V2_prob07": s16.paired_bootstrap_r1(np.asarray(v4["_p07"]) == 1, np.asarray(v2["_p07"]) == 1),
                "V4_vs_V2_pure10": s16.paired_bootstrap_r1(np.asarray(v4["_p10"]) == 1, np.asarray(v2["_p10"]) == 1),
            },
        }

        # Routing & NP-CRC calibrated strictly on cal_r (n=500)
        ca_labels = np.asarray([ACTIONS.index(r["label_action"]) for r in cal_r], dtype=np.int64)
        cal_lora_lg = np.asarray(router_preds[tier]["calib"]["lora_action"], dtype=np.float64)
        tst_lora_lg = np.asarray(router_preds[tier]["test"]["lora_action"], dtype=np.float64)
        cal_zs_lg = np.asarray(router_preds[tier]["calib"]["zs_action"], dtype=np.float64)
        tst_zs_lg = np.asarray(router_preds[tier]["test"]["zs_action"], dtype=np.float64)

        t_lora, _ = fit_temperature(cal_lora_lg, ca_labels)
        t_zs, _ = fit_temperature(cal_zs_lg, ca_labels)

        t_stat = float(cfg.retriever.stat_temp) if tier == "clip4clip_vit_b32_150m" else 0.05
        mlp_pred = _train_msrvtt_mlp_router(router_train_150m, dev_r, stat_temp=t_stat, stat_k=int(cfg.retriever.stat_k), seed=cfg.seed)
        mlp_cal_lg = mlp_pred(cal_r)
        mlp_tst_lg = mlp_pred(tst_r)
        t_mlp, _ = fit_temperature(mlp_cal_lg, ca_labels)

        s16.BUDGET_GRID = [cpq * len(tst_r) for cpq in CALLS_PER_QUERY_GRID]
        cal_v4_fc = [r["v4_fc_scores"] for r in cal_r]
        tst_v4_fc = [r["v4_fc_scores"] for r in tst_r]

        def _margin_probs_scaled(rows_in: list[dict], calib_in: list[dict]) -> np.ndarray:
            cm = np.asarray([float(r["scores"][0] - r["scores"][1]) for r in calib_in], dtype=np.float64)
            q_lo, q_hi = float(np.quantile(cm, 0.35)), float(np.quantile(cm, 0.75))
            inv_sd = 1.5 / max(float(np.std(cm)), 1e-4)
            out_p = np.zeros((len(rows_in), 3), dtype=np.float64)
            for i, r in enumerate(rows_in):
                m = float(r["scores"][0] - r["scores"][1])
                p_acc = 1.0 / (1.0 + math.exp(max(min(-(m - q_hi) * inv_sd, 60.0), -60.0)))
                rem = 1.0 - p_acc
                f_deep = 1.0 / (1.0 + math.exp(max(min((m - q_lo) * inv_sd, 60.0), -60.0)))
                out_p[i, 0] = p_acc
                out_p[i, 1] = rem * (1.0 - f_deep)
                out_p[i, 2] = rem * f_deep
            return out_p

        rout_ab = {
            "margin_threshold": s16.evaluate_router_suite(
                "margin_threshold", _margin_probs_scaled(cal_r, cal_r), _margin_probs_scaled(tst_r, cal_r),
                cal_r, cal_v4_fc, tst_r, tst_v4_fc, dbeta,
            ),
            "score_mlp": s16.evaluate_router_suite(
                "score_mlp", softmax_np(mlp_cal_lg / t_mlp), softmax_np(mlp_tst_lg / t_mlp),
                cal_r, cal_v4_fc, tst_r, tst_v4_fc, dbeta,
            ),
            "zeroshot_jev": s16.evaluate_router_suite(
                "zeroshot_jev", softmax_np(cal_zs_lg / t_zs), softmax_np(tst_zs_lg / t_zs),
                cal_r, cal_v4_fc, tst_r, tst_v4_fc, dbeta,
            ),
            "lora_jev_calibrated": s16.evaluate_router_suite(
                "lora_jev_calibrated", softmax_np(cal_lora_lg / t_lora), softmax_np(tst_lora_lg / t_lora),
                cal_r, cal_v4_fc, tst_r, tst_v4_fc, dbeta,
            ),
        }

        tier_results[tier] = {
            "backbone": tier,
            "benchmark": "MSR-VTT 1K-A JSFusion (1,000 queries x 1,000 videos)",
            "coarse_prompt_ablation": coarse_ablations.get(tier, {"selected_on_dev": "clip4clip_pretrained"}),
            "dev_frozen_fusion": fusion_cfg,
            "verification_ablation": verif_ab,
            "routing_ablation": rout_ab,
        }
        print(
            f"\n[{tier}] MSR-VTT 1K-A SUMMARY: Coarse={coarse_sum['R@1']:.2f}% (R@16={coarse_sum['R@16_top_k_ceiling']:.2f}%) | "
            f"YesNo_PM={verif_ab['V1_yesno_top16']['preserve_margin_log_odds']['new']['R@1']:.2f}% | "
            f"ZS_Blind_PM={verif_ab['V2_zeroshot_3b_blind_cf']['preserve_margin_log_odds']['new']['R@1']:.2f}% | "
            f"GRPO_V4_PM={verif_ab['V4_grpo_3b_plus_jev_fragile']['preserve_margin_log_odds']['new']['R@1']:.2f}% | "
            f"Joint_V5_PM={verif_ab['V5_calibrated_light_plus_grpo_cf']['preserve_margin_log_odds']['new']['R@1']:.2f}%",
            flush=True,
        )

    out_json = ab_dir / "final_msrvtt_backbone_ablation_1k.json"
    out_md = ab_dir / "SUMMARY_MSRVTT_BACKBONE_ABLATION_1K.md"
    write_json(str(out_json), tier_results)
    _write_summary_markdown(tier_results, out_md)

    res_copy_dir = ROOT / "results/choice1_msrvtt_backbone_20261128"
    res_copy_dir.mkdir(parents=True, exist_ok=True)
    write_json(str(res_copy_dir / "final_msrvtt_backbone_ablation_1k.json"), tier_results)
    (res_copy_dir / "SUMMARY_MSRVTT_BACKBONE_ABLATION_1K.md").write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"\n[stage19] COMPLETE! Saved JSON -> {out_json} and Summary -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
