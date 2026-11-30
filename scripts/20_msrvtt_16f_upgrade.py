"""Stage 20: MSR-VTT 1K-A Full 16-Frame Upgrade Across All 3 Retriever Tiers (Dual-GPU 2x4090).

Upgrades MSR-VTT 1K-A (1,000 x 1,000) and Gallery-8 leak-free holdout (500 dev + 500 calib,
1,000 x 1,000) to strictly 16 frames end-to-end, matching ActivityNet's 16-frame protocol and
ICCV 2025 BLiM's 16-frame input configuration:
  - Stage 1 (Coarse):
      * Tier 1 (150M) : CLIP4Clip (ViT-B/32, 16 frames meanP re-encoded + original 12f reference)
      * Tier 2 (2B)   : Qwen3-VL-Embedding-2B (16 uniform frames, max_side=336, dual-GPU bf16)
      * Tier 3 (8B)   : Qwen3-VL-Embedding-8B (16 uniform frames, max_side=336, dual-GPU bf16)
  - Stage 2 (Frozen Verifier):
      * Qwen3-VL-8B-Instruct-FP8 with 16 uniform frames (max_side=336), parallelized across
        GPU 0 and GPU 1 with video-grouped prefix caching and resumable JSONL cache.
  - Stage 3 (Zero-Leakage Calibration & Evaluation):
      * Freezes fusion weights on Gallery-8 dev (n=500), calibrates Temperature + NP-CRC on
        Gallery-8 calib (n=500), and evaluates once on MSR-VTT 1K-A test (n=1,000).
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
os.chdir(ROOT)
for _k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["no_proxy"] = "127.0.0.1,localhost"
_CACHE_ROOT = ROOT / "shiyan/cache"
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
os.environ.setdefault("HF_HOME", str(_CACHE_ROOT / "hf"))
os.environ.setdefault("VLLM_CACHE_ROOT", str(_CACHE_ROOT / "vllm"))
os.environ.setdefault("CUDA_CACHE_PATH", str(_CACHE_ROOT / "cuda"))
os.environ.setdefault("TRITON_CACHE_DIR", str(_CACHE_ROOT / "triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE_ROOT / "inductor"))

sys.path[:0] = [
    str(ROOT),
    str(ROOT / "data/models/router-python-deps"),
    str(ROOT / "data/msrvtt/source/python-deps"),
]

MODEL_ROOT = Path("/media/omnisky/11D1C4300244251B1/xlm/model")
EMBED_BACKBONES = [
    ("qwen3vl_emb_2b", MODEL_ROOT / "Qwen3-VL-Embedding-2B", 8),
    ("qwen3vl_emb_8b", MODEL_ROOT / "Qwen3-VL-Embedding-8B", 4),
]
ALL_TIERS = ["clip4clip_vit_b32_150m", "qwen3vl_emb_2b", "qwen3vl_emb_8b"]
DEFAULT_INST = "Represent the user's input."
RETR_INST = "Retrieve relevant videos matching the video caption."
CALLS_PER_QUERY_GRID = [3, 5, 8, 10, 12, 16, 20, 25, 32]
N_FRAMES = 16


def _get_gpu_uuid(gpu_index: int) -> str:
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()


def _gpu_env(gpu_index: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = _get_gpu_uuid(gpu_index)
    return env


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
# Worker 1: Sharded 16-Frame Video & Text Embedding Worker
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

    def _load_pil_frames_16(frames_dir: str, video_id: str) -> list[Image.Image]:
        paths = load_frame_paths(frames_dir, video_id, N_FRAMES)
        if not paths:
            raise FileNotFoundError(f"No frames for {video_id} in {frames_dir}")
        imgs = []
        for p in paths:
            im = Image.open(p).convert("RGB")
            im.thumbnail((336, 336))
            imgs.append(im)
        return imgs

    device = torch.device("cuda:0")
    model_dir = str(args.worker_model_dir)
    out_dir = Path(args.worker_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_id, n_shards = int(args.worker_shard), int(args.worker_n_shards)
    bs_vid = int(args.worker_batch_size)

    manifest = read_json(str(out_dir / "embed_manifest.json"))
    all_vids = manifest["video_ids"]
    my_vids = all_vids[shard_id::n_shards]

    proc = AutoProcessor.from_pretrained(model_dir, padding_side="right")
    model = Qwen3VLModel.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()

    vid_done_path = out_dir / f"vid_emb_shard{shard_id}.npy"
    vid_part_path = out_dir / f"vid_emb_shard{shard_id}.part.npy"
    if vid_done_path.is_file():
        print(f"[embed shard {shard_id}] Video shard complete: {vid_done_path}", flush=True)
    else:
        completed_list = []
        start_idx = 0
        if vid_part_path.is_file():
            prev = np.load(vid_part_path)
            completed_list.append(prev)
            start_idx = len(prev)
            print(f"[embed shard {shard_id}] Resuming at {start_idx}/{len(my_vids)}", flush=True)

        with torch.inference_mode():
            for i in tqdm(range(start_idx, len(my_vids), bs_vid), desc=f"Shard{shard_id} {out_dir.name} 16f"):
                batch_vids = my_vids[i: i + bs_vid]
                convs, meta = [], []
                for vid in batch_vids:
                    frames = _load_pil_frames_16(manifest["frames_dir"], vid)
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
                if done_cnt % 160 < bs_vid or done_cnt == len(my_vids):
                    np.save(vid_part_path, np.concatenate(completed_list, axis=0))

        vid_arr = np.concatenate(completed_list, axis=0)
        np.save(vid_done_path, vid_arr)
        vid_part_path.unlink(missing_ok=True)

    # Shard 0 also handles caption embeddings (or copies from Stage 19 if captions match)
    if shard_id == 0:
        prev_dir = ROOT / "outputs/msrvtt_backbone_ablation_1k" / out_dir.name
        prev_manifest_path = prev_dir / "embed_manifest.json"
        can_reuse_txt = (
            prev_manifest_path.is_file()
            and read_json(str(prev_manifest_path)).get("captions") == manifest["captions"]
        )
        with torch.inference_mode():
            for key_name, inst in [("caption_default", DEFAULT_INST), ("caption_retr", RETR_INST)]:
                txt_done = out_dir / f"{key_name}.npy"
                if txt_done.is_file():
                    continue
                if can_reuse_txt and (prev_dir / f"{key_name}.npy").is_file():
                    arr = np.load(prev_dir / f"{key_name}.npy")
                    np.save(txt_done, arr)
                    print(f"[embed shard 0] Reused exact {key_name}.npy from Stage 19 ({arr.shape})", flush=True)
                    continue
                texts = manifest["captions"]
                bs_txt = bs_vid * 6
                chunks = []
                for i in tqdm(range(0, len(texts), bs_txt), desc=f"Shard0 {out_dir.name} {key_name}"):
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
                np.save(txt_done, np.concatenate(chunks, axis=0))


# =============================================================================
# Worker 2: 16-Frame CLIP4Clip (150M) Re-encoding + LoRA-JEV + GRPO Hypotheses
# =============================================================================
def run_clip4clip_16f_worker(args) -> None:
    """Encode 16-frame CLIP4Clip meanP embeddings for Gallery-8 + Test (2,000 videos)."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from temp.activitynet_clip4clip import ExtractedFrameGallery, SimpleTokenizer, encode_strings, load_clip4clip
    from cvr.utils import read_json

    out_dir = Path(args.worker_out_dir)
    out_npz = out_dir / "clip4clip_16f_embeddings.npz"
    if out_npz.is_file():
        return
    manifest = read_json(str(out_dir / "clip4clip_16f_manifest.json"))
    device = "cuda:0"
    model = load_clip4clip(device)
    # CLIP4Clip meanP averages 2D ViT-B/32 frame features without temporal pos-emb limit
    model.task_config.max_frames = N_FRAMES
    tok = SimpleTokenizer()

    ds = ExtractedFrameGallery(manifest["video_ids"], manifest["frames_dir"], n_frames=N_FRAMES)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    v_chunks = []
    with torch.inference_mode():
        for frames, mask in dl:
            b, f, c, h, w = frames.shape
            flat = frames.to(device, non_blocking=True).flatten(0, 1)
            mask_d = mask.to(device, non_blocking=True)
            visual_out = model.get_visual_output(flat, mask_d, shaped=True, video_frame=f).float()
            visual_out = visual_out / visual_out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            mask_un = mask_d.float().unsqueeze(-1)
            pooled = (visual_out * mask_un).sum(dim=1) / mask_un.sum(dim=1).clamp_min(1.0)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            v_chunks.append(pooled.cpu().numpy().astype(np.float32))
    vid_emb = np.concatenate(v_chunks, axis=0)
    txt_emb = encode_strings(model, tok, manifest["captions"], device=device, batch_size=128).astype(np.float32)
    logit_scale = float(model.clip.logit_scale.exp().item())
    np.savez(out_npz, video=vid_emb, text=txt_emb, logit_scale=np.array([logit_scale], dtype=np.float32))
    print(f"[clip4clip-16f] Saved 16-frame embeddings (logit_scale={logit_scale:.3f}) -> {out_npz}", flush=True)


def run_phase2_worker(args) -> None:
    import gc as _gc
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from cvr.anet_jev import ClauseCFGRPOTrainer
    from cvr.counterfactual import FRAGILE_TYPES
    from cvr.factory import make_nli
    from cvr.router import JevFormatter, load_router, predict_router
    from cvr.utils import load_config, read_json, set_seed, write_json

    device = torch.device("cuda:0")
    ab_dir = Path(args.worker_out_dir)
    cfg_msrvtt = load_config("outputs/stage2_clip4clip_qwen3vl8b/config.yaml", ["frames.n_frames=16"])
    cfg_anet = load_config("configs/activitynet.yaml", [])
    set_seed(cfg_msrvtt.seed)

    shortlists = read_json(str(ab_dir / "shortlists_3tiers_16f.json"))
    jev_adapter = str(ROOT / "outputs/stage2_clip4clip_qwen3vl8b/router/best")
    tok_jev, model_jev = load_router(cfg_msrvtt.router.base_model, adapter=jev_adapter, device="cuda:0", train=False)
    fmt_jev = JevFormatter(tok_jev, max_len=cfg_msrvtt.router.max_len)
    st_temp = float(cfg_msrvtt.retriever.stat_temp)
    st_k = int(cfg_msrvtt.retriever.stat_k)

    router_preds_out = {}
    for tier in ALL_TIERS:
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
        print(f"[phase2] Completed LoRA-JEV & ZS-JEV predictions for {tier} (16f)", flush=True)

    write_json(str(ab_dir / "shortlists_3tiers_16f.json"), shortlists)
    write_json(str(ab_dir / "router_preds_3tiers_16f.json"), router_preds_out)

    del model_jev, tok_jev
    _gc.collect()
    torch.cuda.empty_cache()

    hyps_path = ab_dir / "hyps_cache_msrvtt_16f.json"
    prev_hyps_path = ROOT / "outputs/msrvtt_backbone_ablation_1k/hyps_cache_msrvtt.json"
    hyps_cache = {"v2_blind": {}, "fragile": {}}
    if prev_hyps_path.is_file():
        old_h = read_json(str(prev_hyps_path))
        hyps_cache["v2_blind"].update(old_h.get("v2_blind", {}))
        hyps_cache["fragile"].update(old_h.get("fragile", {}))
    if hyps_path.is_file():
        cur_h = read_json(str(hyps_path))
        hyps_cache["v2_blind"].update(cur_h.get("v2_blind", {}))
        hyps_cache["fragile"].update(cur_h.get("fragile", {}))

    blind_specs = {}
    frag_specs = {}
    for tier in ALL_TIERS:
        for sp in ("dev", "calib", "test"):
            for r in shortlists[tier][sp]:
                qid = r["qid"]
                if sp == "test" and qid not in hyps_cache["v2_blind"] and qid not in blind_specs:
                    blind_specs[qid] = {
                        "qid": qid, "text": r["text"], "clauses": [r["text"]],
                        "target_clause_idx": 0, "fragile": "auto",
                    }
                fkey = f"{qid}|{r['pred_fragile']}"
                if fkey not in hyps_cache["fragile"] and fkey not in frag_specs:
                    frag_specs[fkey] = {
                        "qid": qid, "text": r["text"], "clauses": [r["text"]],
                        "target_clause_idx": 0, "fragile": r["pred_fragile"],
                    }

    if blind_specs or frag_specs:
        best_grpo_dir = str(ROOT / "outputs/activitynet_1k_qwen3vl8b/choice1_jev_grpo/clause_grpo_3b/best")
        nli = make_nli(cfg_anet, device="cuda:0")
        trainer = ClauseCFGRPOTrainer(cfg_anet, verifier=None, nli=nli, out_dir=str(ab_dir / "_tmp_grpo"))
        if blind_specs:
            b_keys = list(blind_specs.keys())
            b_rows = [blind_specs[k] for k in b_keys]
            v2_raw = trainer.generate_spliced_greedy(b_rows, batch_size=32, disable_lora=True)
            for k, r, h in zip(b_keys, b_rows, v2_raw):
                hyps_cache["v2_blind"][k] = _match_punct(r["text"], h)
        if frag_specs:
            f_keys = list(frag_specs.keys())
            f_rows = [frag_specs[k] for k in f_keys]
            print(f"[phase2] Generating {len(f_rows)} uncached fragile V3/V4 hypotheses...", flush=True)
            v3_raw = trainer.generate_spliced_greedy(f_rows, batch_size=32, disable_lora=True)
            set_peft_model_state_dict(trainer.model, load_file(os.path.join(best_grpo_dir, "adapter_model.safetensors")))
            v4_raw = trainer.generate_spliced_greedy(f_rows, batch_size=32, disable_lora=False)
            for k, r, h3, h4 in zip(f_keys, f_rows, v3_raw, v4_raw):
                hyps_cache["fragile"][k] = {
                    "v3": _match_punct(r["text"], h3),
                    "v4": _match_punct(r["text"], h4),
                }
    write_json(str(hyps_path), hyps_cache)
    print(f"[phase2] Saved counterfactual cache ({len(hyps_cache['fragile'])} fragile entries) -> {hyps_path}", flush=True)


# =============================================================================
# Dual-GPU 16-Frame VLM Cache & Parallel Scoring
# =============================================================================
class GlobalVLMCache16F:
    def __init__(self, paths: list[Path]):
        from cvr.utils import read_jsonl

        self.yes: dict[tuple[str, str], float] = {}
        self.fc: dict[tuple[str, tuple[str, ...], str], float] = {}
        for p in paths:
            if p.is_file():
                for row in read_jsonl(str(p)):
                    if row["kind"] == "yes":
                        self.yes[(row["q"], row["v"])] = float(row["val"])
                    elif row["kind"] == "fc":
                        self.fc[(row["q"], tuple(row["h"]), row["v"])] = float(row["val"])
        print(f"[vlm-cache-16f] Loaded {len(self.yes)} Yes/No and {len(self.fc)} FC 16-frame entries", flush=True)


async def _score_shard_on_gpu(
    gpu_idx: int,
    port: int,
    model_path: str,
    shard_path: Path,
    yes_batch: list[tuple[str, str]],
    fc_batch: list[tuple[str, tuple[str, ...], str]],
) -> None:
    from cvr.factory import make_verifier
    from cvr.utils import gather_progress, load_config
    from temp.run_activitynet_pilot import _start_vlm_server, _wait_vlm_ready

    if not yes_batch and not fc_batch:
        return

    cfg_local = load_config("outputs/stage2_clip4clip_qwen3vl8b/config.yaml", [
        "frames.n_frames=16",
        "frames.max_side=336",
        f"vlm.base_url=http://127.0.0.1:{port}/v1",
        f"vlm.model={model_path}",
    ])
    log_path = shard_path.parent / f"vlm_server_gpu{gpu_idx}.log"
    proc, log_f = _start_vlm_server(model_path, port, str(log_path), gpu_index=gpu_idx)
    try:
        await asyncio.to_thread(_wait_vlm_ready, proc, port, 300)
        verifier = make_verifier(cfg_local)
        verifier.cache_size = 2200
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        async with verifier.client:
            for start in range(0, len(yes_batch), 1600):
                sub = yes_batch[start: start + 1600]
                vals = await gather_progress(
                    [verifier.yes_log_odds(q, v) for q, v in sub],
                    f"GPU{gpu_idx} 16f yes/no {start + 1}-{min(start + 1600, len(yes_batch))}/{len(yes_batch)}",
                )
                with shard_path.open("a", encoding="utf-8") as f:
                    for (q, v), val in zip(sub, vals):
                        f.write(json.dumps({"kind": "yes", "q": q, "v": v, "val": float(val)}, ensure_ascii=False) + "\n")

            for start in range(0, len(fc_batch), 1200):
                sub = fc_batch[start: start + 1200]
                vals = await gather_progress(
                    [verifier.forced_choice(q, list(h), v, n_perm=cfg_local.vlm.n_perm, seed=cfg_local.seed) for q, h, v in sub],
                    f"GPU{gpu_idx} 16f fc {start + 1}-{min(start + 1200, len(fc_batch))}/{len(fc_batch)}",
                )
                with shard_path.open("a", encoding="utf-8") as f:
                    for (q, h, v), val in zip(sub, vals):
                        f.write(json.dumps({"kind": "fc", "q": q, "h": list(h), "v": v, "val": float(val)}, ensure_ascii=False) + "\n")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()


def _build_shortlist_from_sim(sim, queries: list[dict], gallery_vids: list[str], topk: int = 16):
    import numpy as np
    from cvr.metrics import retrieval_metrics
    from cvr.retriever import rank_topk

    rows = rank_topk(sim, queries, gallery_vids, topk)
    ranks = [int(r["gt_rank"]) for r in rows]
    metrics = {
        **retrieval_metrics(ranks),
        "R@16_top_k_ceiling": float(100.0 * np.mean([rk <= topk for rk in ranks])),
    }
    return rows, metrics


def _extract_dual_gpu_16f(tag: str, model_dir: Path, bsz: int, frames_dir: str,
                          video_ids: list[str], captions: list[str], out_dir: Path) -> dict:
    import numpy as np
    from cvr.utils import write_json

    out_dir.mkdir(parents=True, exist_ok=True)
    merged_npz = out_dir / f"{tag}_16f_embeddings.npz"
    if merged_npz.is_file():
        d = np.load(merged_npz)
        return {k: d[k] for k in d.files}

    write_json(str(out_dir / "embed_manifest.json"), {
        "frames_dir": frames_dir,
        "video_ids": video_ids,
        "captions": captions,
        "n_frames": N_FRAMES,
    })
    procs = []
    for shard_id in (0, 1):
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--embed_worker",
            "--worker_model_dir", str(model_dir),
            "--worker_out_dir", str(out_dir),
            "--worker_shard", str(shard_id),
            "--worker_n_shards", "2",
            "--worker_batch_size", str(bsz),
        ]
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=_gpu_env(shard_id))
        procs.append((shard_id, p))
    for shard_id, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"16f embedding worker shard {shard_id} for {tag} failed (code={rc})")

    s0 = np.load(out_dir / "vid_emb_shard0.npy")
    s1 = np.load(out_dir / "vid_emb_shard1.npy")
    vid_emb = np.zeros((len(video_ids), s0.shape[1]), dtype=np.float32)
    vid_emb[0::2] = s0
    vid_emb[1::2] = s1
    c_def = np.load(out_dir / "caption_default.npy")
    c_ret = np.load(out_dir / "caption_retr.npy")
    np.savez(merged_npz, video=vid_emb, caption_default=c_def, caption_retr=c_ret)
    print(f"[Phase 1] Merged 16-frame embeddings for {tag} -> {merged_npz} ({vid_emb.shape})", flush=True)
    return {"video": vid_emb, "caption_default": c_def, "caption_retr": c_ret}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embed_worker", action="store_true")
    ap.add_argument("--clip4clip_worker", action="store_true")
    ap.add_argument("--phase2_worker", action="store_true")
    ap.add_argument("--worker_model_dir", default="")
    ap.add_argument("--worker_out_dir", default="")
    ap.add_argument("--worker_shard", type=int, default=0)
    ap.add_argument("--worker_n_shards", type=int, default=2)
    ap.add_argument("--worker_batch_size", type=int, default=8)
    ap.add_argument("--port_gpu0", type=int, default=18020)
    ap.add_argument("--port_gpu1", type=int, default=18021)
    args = ap.parse_args()

    if args.embed_worker:
        run_embed_worker(args)
        return
    if args.clip4clip_worker:
        run_clip4clip_16f_worker(args)
        return
    if args.phase2_worker:
        run_phase2_worker(args)
        return

    import numpy as np
    from cvr.utils import load_config, read_json, read_jsonl, set_seed, write_json

    vlm_model_path = "/media/omnisky/11D1C4300244251B1/xlm/model/Qwen3-VL-8B-Instruct-FP8"
    cfg = load_config("outputs/stage2_clip4clip_qwen3vl8b/config.yaml", [
        "frames.n_frames=16",
        "frames.max_side=336",
        f"vlm.model={vlm_model_path}",
    ])
    set_seed(cfg.seed)

    ab_dir = ROOT / "outputs/msrvtt_backbone_ablation_1k_16f"
    ab_dir.mkdir(parents=True, exist_ok=True)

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
    test_vids = sorted(set(v_test_all))
    all_vids_to_encode = g8_vids + test_vids
    all_queries_to_encode = g8_queries + q_test_all
    all_captions = [q["text"] for q in all_queries_to_encode]
    frames_dir = str(ROOT / "data/msrvtt/frames")

    # =========================================================================
    # PHASE 1: Dual-GPU 16-Frame Embedding Extraction (150M, 2B, 8B)
    # =========================================================================
    c4c_npz = ab_dir / "clip4clip_16f_embeddings.npz"
    if not c4c_npz.is_file():
        write_json(str(ab_dir / "clip4clip_16f_manifest.json"), {
            "frames_dir": frames_dir,
            "video_ids": all_vids_to_encode,
            "captions": all_captions,
        })
        rc = subprocess.call(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--clip4clip_worker", "--worker_out_dir", str(ab_dir)],
            cwd=str(ROOT),
            env=_gpu_env(0),
        )
        if rc != 0:
            raise RuntimeError(f"CLIP4Clip 16f worker failed with code {rc}")

    emb_map = {}
    for tag, mdir, bsz in EMBED_BACKBONES:
        emb_map[tag] = _extract_dual_gpu_16f(
            tag, mdir, bsz, frames_dir, all_vids_to_encode, all_captions, ab_dir / tag
        )

    shortlists_path = ab_dir / "shortlists_3tiers_16f.json"
    coarse_ablations_path = ab_dir / "coarse_ablations_16f.json"
    if not shortlists_path.is_file():
        shortlists = {}
        coarse_ablations = {}
        k_top = int(cfg.retriever.topk)

        # Tier 1: 150M CLIP4Clip (16 frames!)
        c4c = np.load(c4c_npz)
        scale_c4c = float(c4c["logit_scale"][0])
        sim_g8_150m = (c4c["text"][:1000] @ c4c["video"][:1000].T) * scale_c4c
        sim_tst_150m = (c4c["text"][1000:] @ c4c["video"][1000:].T) * scale_c4c
        g8_rows_150m, g8_m_150m = _build_shortlist_from_sim(sim_g8_150m, g8_queries, g8_vids, topk=k_top)
        for r, q in zip(g8_rows_150m, g8_queries):
            r["split"] = q["split"]
        tst_rows_150m, tst_m_150m = _build_shortlist_from_sim(sim_tst_150m, q_test_all, test_vids, topk=k_top)
        print(f"[clip4clip_vit_b32_150m 16f] Test Coarse: R@1={tst_m_150m['R@1']:.2f}%, R@16={tst_m_150m['R@16_top_k_ceiling']:.2f}%", flush=True)
        shortlists["clip4clip_vit_b32_150m"] = {
            "dev": [r for r in g8_rows_150m if r["split"] == "dev"],
            "calib": [r for r in g8_rows_150m if r["split"] == "calib"],
            "test": tst_rows_150m,
        }
        coarse_ablations["clip4clip_vit_b32_150m"] = {"n_frames": 16, "g8": g8_m_150m, "test": tst_m_150m}

        # Tiers 2 & 3: Qwen3-VL-Embedding 2B & 8B (16 frames!)
        for tag, _, _ in EMBED_BACKBONES:
            emb = emb_map[tag]
            v_g8, v_tst = emb["video"][:1000], emb["video"][1000:]
            c_def_g8, c_def_tst = emb["caption_default"][:1000], emb["caption_default"][1000:]
            c_ret_g8, c_ret_tst = emb["caption_retr"][:1000], emb["caption_retr"][1000:]

            dev_q = g8_queries[:500]
            mode_sims_dev = {
                "caption_default": c_def_g8[:500] @ v_g8.T,
                "caption_retr": c_ret_g8[:500] @ v_g8.T,
                "caption_ensemble": 0.5 * (c_def_g8[:500] + c_ret_g8[:500]) @ v_g8.T,
            }
            dev_metrics = {m: _build_shortlist_from_sim(s, dev_q, g8_vids, topk=k_top)[1] for m, s in mode_sims_dev.items()}
            best_mode = max(dev_metrics.keys(), key=lambda m: (dev_metrics[m]["R@1"], dev_metrics[m]["R@16_top_k_ceiling"]))

            def _pick_q(c_d, c_r, mode_name: str):
                if mode_name == "caption_default":
                    return c_d
                if mode_name == "caption_retr":
                    return c_r
                q_ens = 0.5 * (c_d + c_r)
                return q_ens / np.maximum(np.linalg.norm(q_ens, axis=-1, keepdims=True), 1e-12)

            sim_g8 = _pick_q(c_def_g8, c_ret_g8, best_mode) @ v_g8.T
            sim_tst = _pick_q(c_def_tst, c_ret_tst, best_mode) @ v_tst.T
            g8_rows, _ = _build_shortlist_from_sim(sim_g8, g8_queries, g8_vids, topk=k_top)
            for r, q in zip(g8_rows, g8_queries):
                r["split"] = q["split"]
            tst_rows, tst_m = _build_shortlist_from_sim(sim_tst, q_test_all, test_vids, topk=k_top)
            print(f"[{tag} 16f] Best mode={best_mode} | Test Coarse: R@1={tst_m['R@1']:.2f}%, R@5={tst_m['R@5']:.2f}%, R@16={tst_m['R@16_top_k_ceiling']:.2f}%", flush=True)
            shortlists[tag] = {
                "dev": [r for r in g8_rows if r["split"] == "dev"],
                "calib": [r for r in g8_rows if r["split"] == "calib"],
                "test": tst_rows,
            }
            coarse_ablations[tag] = {"n_frames": 16, "selected_on_dev": best_mode, "dev_modes": dev_metrics, "test": tst_m}

        write_json(str(shortlists_path), shortlists)
        write_json(str(coarse_ablations_path), coarse_ablations)

    # =========================================================================
    # PHASE 2: Router + GRPO Counterfactuals Subprocess (GPU 0)
    # =========================================================================
    if not (ab_dir / "hyps_cache_msrvtt_16f.json").is_file() or not (ab_dir / "router_preds_3tiers_16f.json").is_file():
        rc = subprocess.call(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--phase2_worker", "--worker_out_dir", str(ab_dir)],
            cwd=str(ROOT),
            env=_gpu_env(0),
        )
        if rc != 0:
            raise RuntimeError(f"Phase 2 worker failed with code {rc}")

    shortlists = read_json(str(shortlists_path))
    coarse_ablations = read_json(str(coarse_ablations_path))
    router_preds = read_json(str(ab_dir / "router_preds_3tiers_16f.json"))
    hyps_cache = read_json(str(ab_dir / "hyps_cache_msrvtt_16f.json"))

    # =========================================================================
    # PHASE 3: Dual-GPU 16-Frame VLM Verification (GPU 0 + GPU 1 Parallel)
    # =========================================================================
    shard0_jsonl = ab_dir / "vlm_cache_16f_gpu0.jsonl"
    shard1_jsonl = ab_dir / "vlm_cache_16f_gpu1.jsonl"
    vlm_cache = GlobalVLMCache16F([shard0_jsonl, shard1_jsonl])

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

    miss_yes = sorted([x for x in yes_needed if x not in vlm_cache.yes], key=lambda x: (x[1], x[0]))
    miss_fc = sorted([x for x in fc_needed if x not in vlm_cache.fc], key=lambda x: (x[2], x[0], x[1]))
    print(f"[Phase 3 16f] Missing Yes/No: {len(miss_yes)}/{len(yes_needed)} | Missing FC: {len(miss_fc)}/{len(fc_needed)}", flush=True)

    if miss_yes or miss_fc:
        # Partition by video_id hash/contiguous half so each video lives on ONE GPU's prefix cache!
        all_missing_vids = sorted({v for _, v in miss_yes} | {v for _, _, v in miss_fc})
        gpu0_vids = set(all_missing_vids[: len(all_missing_vids) // 2])
        yes_g0 = [x for x in miss_yes if x[1] in gpu0_vids]
        yes_g1 = [x for x in miss_yes if x[1] not in gpu0_vids]
        fc_g0 = [x for x in miss_fc if x[2] in gpu0_vids]
        fc_g1 = [x for x in miss_fc if x[2] not in gpu0_vids]

        async def _run_dual():
            await asyncio.gather(
                _score_shard_on_gpu(0, args.port_gpu0, vlm_model_path, shard0_jsonl, yes_g0, fc_g0),
                _score_shard_on_gpu(1, args.port_gpu1, vlm_model_path, shard1_jsonl, yes_g1, fc_g1),
            )

        asyncio.run(_run_dual())
        vlm_cache = GlobalVLMCache16F([shard0_jsonl, shard1_jsonl])

    # =========================================================================
    # PHASE 4: Leak-Free Calibration, Routing Pareto, NP-CRC & Bootstrap Tests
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

    spec19 = importlib.util.spec_from_file_location("stage19", ROOT / "scripts/19_backbone_ablation_msrvtt.py")
    s19 = importlib.util.module_from_spec(spec19)
    sys.modules["stage19"] = s19
    spec19.loader.exec_module(s19)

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

        # Also refit Yes/No-only margin-preserving weights on dev for fair V1 comparison
        best_pm_yes = (-1.0, 16.0, 0.25)
        for wc in wc_grid:
            for wy in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.75, 1.0]:
                hits = [
                    r["cands"][int(np.argmax(
                        wc * np.asarray(r["scores"][:k_deep])
                        + wy * np.clip(np.asarray(r["yes_log_odds"][:k_deep], dtype=np.float64), -8.0, 8.0)
                    ))] == r["gt"]
                    for r in dev_r
                ]
                if float(np.mean(hits)) > best_pm_yes[0]:
                    best_pm_yes = (float(np.mean(hits)), wc, wy)

        dbeta = best_dir_cfg[1]
        jbeta, jgamma = best_jnt_cfg[1], best_jnt_cfg[2]
        pm_wc_d, pm_wf_d = best_pm_dir[1], best_pm_dir[2]
        pm_wc_j, pm_wf_j, pm_wy_j = best_pm_jnt[1], best_pm_jnt[2], best_pm_jnt[3]
        pm_wc_y, pm_wy_y = best_pm_yes[1], best_pm_yes[2]

        fusion_cfg = {
            "direct_beta": dbeta,
            "direct_dev_r1": 100.0 * best_dir_cfg[0],
            "joint_beta": jbeta,
            "joint_gamma_yes": jgamma,
            "joint_dev_r1": 100.0 * best_jnt_cfg[0],
            "preserve_margin_yes_weights": {"w_coarse": pm_wc_y, "w_yes": pm_wy_y},
            "preserve_margin_yes_dev_r1": 100.0 * best_pm_yes[0],
            "preserve_margin_direct_weights": {"w_coarse": pm_wc_d, "w_fc": pm_wf_d},
            "preserve_margin_direct_dev_r1": 100.0 * best_pm_dir[0],
            "preserve_margin_joint_weights": {"w_coarse": pm_wc_j, "w_fc": pm_wf_j, "w_yes": pm_wy_j},
            "preserve_margin_joint_dev_r1": 100.0 * best_pm_jnt[0],
        }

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
                pm_wc_y * np.asarray(r["scores"][:k_deep])
                + pm_wy_y * np.clip(np.asarray(r["yes_log_odds"][:k_deep], dtype=np.float64), -8.0, 8.0),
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
                "V4_vs_V2_pure10": s16.paired_bootstrap_r1(np.asarray(v4["_p10"]) == 1, np.asarray(v2["_p10"]) == 1),
            },
        }

        ca_labels = np.asarray([ACTIONS.index(r["label_action"]) for r in cal_r], dtype=np.int64)
        cal_lora_lg = np.asarray(router_preds[tier]["calib"]["lora_action"], dtype=np.float64)
        tst_lora_lg = np.asarray(router_preds[tier]["test"]["lora_action"], dtype=np.float64)
        cal_zs_lg = np.asarray(router_preds[tier]["calib"]["zs_action"], dtype=np.float64)
        tst_zs_lg = np.asarray(router_preds[tier]["test"]["zs_action"], dtype=np.float64)

        t_lora, _ = fit_temperature(cal_lora_lg, ca_labels)
        t_zs, _ = fit_temperature(cal_zs_lg, ca_labels)

        t_stat = float(cfg.retriever.stat_temp) if tier == "clip4clip_vit_b32_150m" else 0.05
        mlp_pred = s19._train_msrvtt_mlp_router(router_train_150m, dev_r, stat_temp=t_stat, stat_k=int(cfg.retriever.stat_k), seed=cfg.seed)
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
            "n_frames_retriever": 16,
            "n_frames_vlm": 16,
            "benchmark": "MSR-VTT 1K-A JSFusion (1,000 queries x 1,000 videos, 16 frames)",
            "coarse_prompt_ablation": coarse_ablations.get(tier, {}),
            "dev_frozen_fusion": fusion_cfg,
            "verification_ablation": verif_ab,
            "routing_ablation": rout_ab,
        }
        print(
            f"\n[{tier} 16F] MSR-VTT 1K-A: Coarse={coarse_sum['R@1']:.2f}% (R@16={coarse_sum['R@16_top_k_ceiling']:.2f}%) | "
            f"PureYesNo_HFR={verif_ab['V1_yesno_top16']['pure_vlm_beta10']['flips']['HFR']:.2f}% | "
            f"YesNo_PM={verif_ab['V1_yesno_top16']['preserve_margin_log_odds']['new']['R@1']:.2f}% | "
            f"GRPO_V4_PM={verif_ab['V4_grpo_3b_plus_jev_fragile']['preserve_margin_log_odds']['new']['R@1']:.2f}% | "
            f"Joint_V5_PM={verif_ab['V5_calibrated_light_plus_grpo_cf']['preserve_margin_log_odds']['new']['R@1']:.2f}% (Cal={verif_ab['V5_calibrated_light_plus_grpo_cf']['calibrated_log_odds']['new']['R@1']:.2f}%)",
            flush=True,
        )

    out_json = ab_dir / "final_msrvtt_backbone_ablation_1k_16f.json"
    write_json(str(out_json), tier_results)
    res_dir = ROOT / "results/msrvtt_16f_and_rerank_20261130"
    res_dir.mkdir(parents=True, exist_ok=True)
    write_json(str(res_dir / "final_msrvtt_backbone_ablation_1k_16f.json"), tier_results)
    print(f"\n[stage20] COMPLETE! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
