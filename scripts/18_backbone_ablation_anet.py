"""Stage 18: 3-Tier Retriever Backbone Scaling Ablation on ActivityNet val_1 Full (4,917 x 4,917).

Compares three retriever scales across two orders of magnitude under the exact same
zero-leakage evaluation protocol on ActivityNet Captions val_1 (4,917 queries x 4,917 videos):
  - Tier 1 (150M) : CLIP4Clip (ViT-B/32)            [already evaluated in Stage 17]
  - Tier 2 (2B)   : Qwen/Qwen3-VL-Embedding-2B      [dual-GPU 2x4090 bf16 extraction]
  - Tier 3 (8B)   : Qwen/Qwen3-VL-Embedding-8B      [dual-GPU 2x4090 bf16 extraction]

Key design features:
  1. Waits on the resumable hf-mirror downloader lock so background model downloads
     seamlessly hand off to dual-GPU feature extraction.
  2. Encodes both gallery_2 (500 dev + 500 calib from train.json) and val_1 full (4,917)
     so fusion weights (dev) and Temperature + CRC / NP-CRC thresholds (calib) are
     calibrated strictly without leakage in each backbone's native similarity space.
  3. Global deduplicated VLM verification cache reuses all previously scored (query, video)
     and (query, hyps, video) pairs across 150M, 2B, and 8B Top-16 shortlists, cutting
     VLM verification calls by ~60-75% with 0 mathematical approximation.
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

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from tqdm import tqdm

from cvr.anet_jev import (
    ACTIVE_FRAGILE_TYPES,
    CLAUSE_BINS,
    ClauseCFGRPOTrainer,
    ClauseJevFormatter,
    extract_anet_labels,
    minmax_1d,
    predict_clause_jev,
    rank_of_gt,
    resolve_predicted_clause_idx,
    score_deep_candidates,
)
from cvr.calibration import fit_temperature
from cvr.data import load_frame_paths
from cvr.factory import make_nli, make_verifier
from cvr.metrics import retrieval_metrics, summarize_ranks
from cvr.rerank import new_gt_rank, rerank_topk
from cvr.retriever import rank_topk
from cvr.router import load_router
from cvr.utils import (
    add_common_args,
    gather_progress,
    load_config,
    read_json,
    read_jsonl,
    set_seed,
    softmax_np,
    work_path,
    write_json,
    write_jsonl,
)
from temp.download_qwen3_vl_emb import MODEL_ROOT, ensure_models_downloaded
from temp.run_activitynet_pilot import _start_vlm_server, _wait_vlm_ready

BACKBONES = [
    ("qwen3vl_emb_2b", MODEL_ROOT / "Qwen3-VL-Embedding-2B", 8),
    ("qwen3vl_emb_8b", MODEL_ROOT / "Qwen3-VL-Embedding-8B", 4),
]
DEFAULT_INST = "Represent the user's input."
RETR_INST = "Retrieve relevant videos matching the multi-sentence video description."
CALLS_PER_QUERY_GRID = [3, 5, 8, 10, 12, 16, 20, 25, 32]


def _pool_last_token(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    flipped = attention_mask.flip(dims=[1])
    last_pos = flipped.argmax(dim=1)
    col = attention_mask.shape[1] - last_pos - 1
    row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    emb = hidden_state[row, col].float()
    return F.normalize(emb, p=2, dim=-1)


def _load_pil_frames(frames_dir: str, video_id: str, n_frames: int = 16, max_side: int = 336) -> list[Image.Image]:
    paths = load_frame_paths(frames_dir, video_id, n_frames)
    if not paths:
        raise FileNotFoundError(f"No frames for {video_id} in {frames_dir}")
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((max_side, max_side))
        imgs.append(im)
    return imgs


# ----------------------------------------------------------------------------- Dual-GPU Worker Mode
@torch.inference_mode()
def run_embed_worker(args) -> None:
    from transformers import AutoProcessor, Qwen3VLModel

    device = torch.device("cuda:0")
    model_dir = str(args.worker_model_dir)
    out_dir = Path(args.worker_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_id, n_shards = args.worker_shard, args.worker_n_shards
    bs_vid = args.worker_batch_size

    proc = AutoProcessor.from_pretrained(model_dir, padding_side="right")
    model = Qwen3VLModel.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()

    manifest = read_json(str(out_dir / "embed_manifest.json"))
    all_vids = manifest["video_ids"]
    my_vids = all_vids[shard_id::n_shards]

    vid_done_path = out_dir / f"vid_emb_shard{shard_id}.npy"
    vid_part_path = out_dir / f"vid_emb_shard{shard_id}.part.npy"
    if vid_done_path.is_file():
        print(f"[worker {shard_id}] Video shard already complete ({vid_done_path})", flush=True)
    else:
        completed_list = []
        start_idx = 0
        if vid_part_path.is_file():
            prev = np.load(vid_part_path)
            completed_list.append(prev)
            start_idx = len(prev)
            print(f"[worker {shard_id}] Resuming video shard at {start_idx}/{len(my_vids)}", flush=True)

        for i in tqdm(range(start_idx, len(my_vids), bs_vid), desc=f"GPU{shard_id} videos"):
            batch_vids = my_vids[i: i + bs_vid]
            convs = []
            meta = []
            for vid in batch_vids:
                frames = _load_pil_frames(manifest["frames_dir"], vid, n_frames=16, max_side=336)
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
            if done_cnt % 240 < bs_vid or done_cnt == len(my_vids):
                arr = np.concatenate(completed_list, axis=0)
                np.save(vid_part_path, arr)

        final_vid = np.concatenate(completed_list, axis=0) if completed_list else np.zeros((0, model.config.text_config.hidden_size), dtype=np.float32)
        np.save(vid_done_path, final_vid)
        vid_part_path.unlink(missing_ok=True)

    # Encode text shards (default paragraph, retrieval-instruct paragraph, and clauses)
    for key_name, inst in [
        ("para_default", DEFAULT_INST),
        ("para_retr", RETR_INST),
        ("clauses_default", DEFAULT_INST),
    ]:
        txt_done = out_dir / f"{key_name}_shard{shard_id}.npy"
        if txt_done.is_file():
            continue
        texts = manifest[key_name][shard_id::n_shards]
        bs_txt = bs_vid * 4
        chunks = []
        for i in tqdm(range(0, len(texts), bs_txt), desc=f"GPU{shard_id} {key_name}"):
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
                processor_kwargs={"padding": True, "truncation": True, "max_length": 2048},
            )
            inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
            out = model(**inp)
            emb = _pool_last_token(out.last_hidden_state, inp["attention_mask"]).cpu().numpy().astype(np.float32)
            chunks.append(emb)
        arr = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, model.config.text_config.hidden_size), dtype=np.float32)
        np.save(txt_done, arr)


def extract_backbone_dual_gpu(
    tag: str,
    model_dir: Path,
    batch_size: int,
    frames_dir: str,
    video_ids: list[str],
    paragraphs: list[str],
    flat_clauses: list[str],
    out_dir: Path,
) -> dict[str, np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_npz = out_dir / f"{tag}_embeddings.npz"
    if merged_npz.is_file():
        print(f"[{tag}] Loaded complete cached embeddings from {merged_npz}", flush=True)
        z = np.load(merged_npz)
        return {k: z[k] for k in z.files}

    manifest_path = out_dir / "embed_manifest.json"
    write_json(
        str(manifest_path),
        {
            "frames_dir": frames_dir,
            "video_ids": video_ids,
            "para_default": paragraphs,
            "para_retr": paragraphs,
            "clauses_default": flat_clauses,
        },
    )

    gpu_uuids = [
        subprocess.check_output(["nvidia-smi", "-i", str(g), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        for g in (0, 1)
    ]
    procs = []
    for s in (0, 1):
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuids[s]
        env["HF_HUB_OFFLINE"] = "1"
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--worker_mode",
            "--worker_model_dir", str(model_dir),
            "--worker_out_dir", str(out_dir),
            "--worker_shard", str(s),
            "--worker_n_shards", "2",
            "--worker_batch_size", str(batch_size),
        ]
        procs.append(subprocess.Popen(cmd, cwd=str(ROOT), env=env))

    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise RuntimeError(f"[{tag}] Embedding worker failed with exit codes {codes}")

    def _interleave(prefix: str, total_len: int) -> np.ndarray:
        s0 = np.load(out_dir / f"{prefix}_shard0.npy")
        s1 = np.load(out_dir / f"{prefix}_shard1.npy")
        full = np.zeros((total_len, s0.shape[1]), dtype=np.float32)
        full[0::2] = s0
        full[1::2] = s1
        return full

    res = {
        "video": _interleave("vid_emb", len(video_ids)),
        "para_default": _interleave("para_default", len(paragraphs)),
        "para_retr": _interleave("para_retr", len(paragraphs)),
        "clauses": _interleave("clauses_default", len(flat_clauses)),
    }
    np.savez(merged_npz, **res)
    print(f"[{tag}] Saved merged dual-GPU embeddings -> {merged_npz}", flush=True)
    return res


def build_shortlist_rows(
    queries: list[dict],
    q_para_def: np.ndarray,
    q_para_ret: np.ndarray,
    q_clauses_list: list[np.ndarray],
    gallery_ids: list[str],
    vid_emb: np.ndarray,
    topk: int,
    mode: str,
) -> tuple[list[dict], dict]:
    q_clause_mean = np.stack([
        c.mean(axis=0) / (np.linalg.norm(c.mean(axis=0)) + 1e-12) for c in q_clauses_list
    ])
    q_def_c = F.normalize(torch.tensor(0.75 * q_para_def + 0.25 * q_clause_mean), dim=-1).numpy()
    q_ret_c = F.normalize(torch.tensor(0.75 * q_para_ret + 0.25 * q_clause_mean), dim=-1).numpy()

    sim_modes = {
        "para_default": q_para_def @ vid_emb.T,
        "para_retr": q_para_ret @ vid_emb.T,
        "para_default_plus_clause": q_def_c @ vid_emb.T,
        "para_retr_plus_clause": q_ret_c @ vid_emb.T,
    }

    gid_map = {g: i for i, g in enumerate(gallery_ids)}
    mode_metrics = {}
    for mname, smat in sim_modes.items():
        rks = []
        for qi, q in enumerate(queries):
            order = np.argsort(-smat[qi], kind="stable")
            gi = gid_map[q["video_id"]]
            rks.append(int(np.flatnonzero(order == gi)[0]) + 1)
        arr = np.asarray(rks)
        mode_metrics[mname] = {
            **retrieval_metrics(arr),
            "R@16_top_k_ceiling": float(100.0 * np.mean(arr <= topk)),
        }

    chosen_sim = sim_modes[mode]
    rows = rank_topk(chosen_sim, queries, gallery_ids, topk)
    q_meta = {q["qid"]: q for q in queries}
    for qi, row in enumerate(rows):
        q = q_meta[row["qid"]]
        clauses = q.get("clauses") or [q["text"]]
        ce = q_clauses_list[qi]  # (n_c, D)
        cand_idx = [gid_map[cid] for cid in row["cands"][:topk]]
        c_cand_sim = ce @ vid_emb[cand_idx].T  # (n_c, K)
        c_top1 = c_cand_sim[:, 0].tolist()
        c_runner = c_cand_sim[:, 1:5].max(axis=1).tolist() if c_cand_sim.shape[1] > 1 else c_top1
        c_gap = [round(float(a - b), 5) for a, b in zip(c_top1, c_runner)]

        row["clauses"] = clauses
        row["timestamps"] = q.get("timestamps", [])
        row["duration"] = q.get("duration", 0.0)
        row["clause_top1_sim"] = [round(float(x), 5) for x in c_top1]
        row["clause_top1_gap"] = c_gap
    return rows, mode_metrics


# ----------------------------------------------------------------------------- Global Deduplicated VLM Cache
class GlobalVLMCache:
    def __init__(self, cache_jsonl_path: Path):
        self.path = cache_jsonl_path
        self.yes: dict[tuple[str, str], float] = {}
        self.fc: dict[tuple[str, tuple[str, ...], str], float] = {}
        if self.path.is_file():
            for row in read_jsonl(str(self.path)):
                if row["kind"] == "yes":
                    self.yes[(row["q"], row["v"])] = float(row["val"])
                elif row["kind"] == "fc":
                    self.fc[(row["q"], tuple(row["h"]), row["v"])] = float(row["val"])

    def seed_from_existing_runs(self, cfg) -> None:
        # 1. Seed from Stage 17 val_1 4,917 scores (78,672 pairs x 4 modes!)
        s17_dir = Path(work_path(cfg, "val1_full_4917", ""))
        r4917 = s17_dir / "retrieval_val1_full_enriched.jsonl"
        h4917 = s17_dir / "all_hyps_4917.jsonl"
        v4917 = s17_dir / "vlm_scores_4917.jsonl"
        if r4917.is_file() and h4917.is_file() and v4917.is_file():
            qmap = {r["qid"]: r for r in read_jsonl(str(r4917))}
            hmap = {h["qid"]: h for h in read_jsonl(str(h4917))}
            for s in read_jsonl(str(v4917)):
                qid = s["qid"]
                r = qmap[qid]
                hm = hmap[qid]
                qtext = r["text"]
                for j, vid in enumerate(r["cands"][: len(s["yes_log_odds"])]):
                    self.yes.setdefault((qtext, vid), float(s["yes_log_odds"][j]))
                    if hm["v2_blind"]:
                        self.fc.setdefault((qtext, tuple(hm["v2_blind"]), vid), float(s["v2_fc_scores"][j]))
                    if hm["v3_zs_clause"]:
                        self.fc.setdefault((qtext, tuple(hm["v3_zs_clause"]), vid), float(s["v3_fc_scores"][j]))
                    if hm["v4_grpo_clause"]:
                        self.fc.setdefault((qtext, tuple(hm["v4_grpo_clause"]), vid), float(s["v4_fc_scores"][j]))

        # 2. Seed Yes/No from Stage 15 router_data_3000 (dev + calib!)
        rd3000 = Path(work_path(cfg, "router_data", "router_data_3000.jsonl"))
        if rd3000.is_file():
            for r in read_jsonl(str(rd3000)):
                if r.get("split") in ("dev", "calib") and "yes_log_odds" in r:
                    for j, vid in enumerate(r["cands"][: len(r["yes_log_odds"])]):
                        self.yes.setdefault((r["text"], vid), float(r["yes_log_odds"][j]))

        print(f"[vlm-cache] Seeded {len(self.yes)} Yes/No pairs and {len(self.fc)} Forced-Choice tuples!", flush=True)

    async def score_missing(self, cfg, yes_needed: set[tuple[str, str]],
                            fc_needed: set[tuple[str, tuple[str, ...], str]]) -> None:
        miss_yes = sorted([x for x in yes_needed if x not in self.yes], key=lambda x: x[1])
        miss_fc = sorted([x for x in fc_needed if x not in self.fc], key=lambda x: x[2])
        print(
            f"[vlm-cache] Cache hit summary: Yes/No missing {len(miss_yes)}/{len(yes_needed)} "
            f"({100*(1 - len(miss_yes)/max(len(yes_needed),1)):.1f}% hit) | "
            f"FC missing {len(miss_fc)}/{len(fc_needed)} "
            f"({100*(1 - len(miss_fc)/max(len(fc_needed),1)):.1f}% hit)",
            flush=True,
        )
        if not miss_yes and not miss_fc:
            return

        verifier = make_verifier(cfg)
        verifier.cache_size = 6000
        self.path.parent.mkdir(parents=True, exist_ok=True)

        async with verifier.client:
            for start in range(0, len(miss_yes), 2000):
                batch = miss_yes[start: start + 2000]
                vals = await gather_progress(
                    [verifier.yes_log_odds(q, v) for q, v in batch],
                    f"uncached yes/no {start + 1}-{min(start + 2000, len(miss_yes))}/{len(miss_yes)}",
                )
                with self.path.open("a", encoding="utf-8") as f:
                    for (q, v), val in zip(batch, vals):
                        fval = float(val)
                        self.yes[(q, v)] = fval
                        f.write(json.dumps({"kind": "yes", "q": q, "v": v, "val": fval}, ensure_ascii=False) + "\n")

            for start in range(0, len(miss_fc), 1500):
                batch = miss_fc[start: start + 1500]
                vals = await gather_progress(
                    [verifier.forced_choice(q, list(h), v, n_perm=cfg.vlm.n_perm, seed=cfg.seed) for q, h, v in batch],
                    f"uncached fc {start + 1}-{min(start + 1500, len(miss_fc))}/{len(miss_fc)}",
                )
                with self.path.open("a", encoding="utf-8") as f:
                    for (q, h, v), val in zip(batch, vals):
                        fval = float(val)
                        self.fc[(q, h, v)] = fval
                        f.write(json.dumps({"kind": "fc", "q": q, "h": list(h), "v": v, "val": fval}, ensure_ascii=False) + "\n")


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--worker_mode", action="store_true")
    ap.add_argument("--worker_model_dir", default="")
    ap.add_argument("--worker_out_dir", default="")
    ap.add_argument("--worker_shard", type=int, default=0)
    ap.add_argument("--worker_n_shards", type=int, default=2)
    ap.add_argument("--worker_batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--autostart_vlm", action="store_true")
    ap.add_argument("--vlm_gpu", type=int, default=1)
    ap.add_argument("--vlm_port", type=int, default=8026)
    args = ap.parse_args()

    if args.worker_mode:
        run_embed_worker(args)
        return

    # Ensure both 2B and 8B models finish downloading from hf-mirror.com with resume
    ensure_models_downloaded(max_workers=4)

    for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(k, None)
    os.environ["HF_HUB_OFFLINE"] = "1"

    spec16 = importlib.util.spec_from_file_location("stage16", ROOT / "scripts/16_train_anet_jev_and_grpo.py")
    s16 = importlib.util.module_from_spec(spec16)
    sys.modules["stage16"] = s16
    spec16.loader.exec_module(s16)

    cfg = load_config(args.config, args.set)
    set_seed(cfg.seed)

    ab_dir = Path(work_path(cfg, "backbone_ablation_4917", ""))
    ab_dir.mkdir(parents=True, exist_ok=True)

    # Load gallery_2 (500 dev + 500 calib from train.json) and val_1 full (4,917)
    router_rows_150m = read_jsonl(work_path(cfg, "router_data", "router_data_3000.jsonl"))
    train_rows_150m = [r for r in router_rows_150m if r["split"] == "train"]
    g2_rows_base = [r for r in router_rows_150m if r["split"] in ("dev", "calib")]
    g2_queries = [
        {"qid": r["qid"], "text": r["text"], "video_id": r["gt"], "clauses": r["clauses"],
         "timestamps": r.get("timestamps", []), "duration": r.get("duration", 0.0), "split": r["split"],
         "label_action": r["label_action"], "label_clause": r["label_clause"], "label_fragile": r["label_fragile"]}
        for r in g2_rows_base
    ]
    g2_vids = sorted({q["video_id"] for q in g2_queries})

    d = cfg.paths.data_dir
    val1_videos = read_jsonl(os.path.join(d, "videos_val1_full.jsonl"))
    val1_queries = read_jsonl(os.path.join(d, "queries_val1_full.jsonl"))
    val1_vids = [v["video_id"] for v in val1_videos]

    # Combine unique videos (1,000 g2 + 4,917 val1 = 5,917) and queries (1,000 + 4,917 = 5,917)
    all_vids = g2_vids + val1_vids
    all_queries = g2_queries + val1_queries
    all_paragraphs = [q["text"] for q in all_queries]
    flat_clauses = []
    clause_slices = []
    for q in all_queries:
        cs = q.get("clauses") or [q["text"]]
        s_idx = len(flat_clauses)
        flat_clauses.extend(cs)
        clause_slices.append((s_idx, s_idx + len(cs)))

    # =========================================================================
    # PHASE 1: Dual-GPU Embedding Extraction & Shortlist Construction (2B & 8B)
    # =========================================================================
    backbone_shortlists = {}
    coarse_ablations = {}
    for tag, mdir, bsz in BACKBONES:
        emb = extract_backbone_dual_gpu(
            tag, mdir, bsz, cfg.paths.frames_dir, all_vids, all_paragraphs, flat_clauses, ab_dir / tag
        )
        n_g2_v = len(g2_vids)
        n_g2_q = len(g2_queries)

        g2_vid_emb = emb["video"][:n_g2_v]
        v1_vid_emb = emb["video"][n_g2_v:]

        g2_clauses = [emb["clauses"][a:b] for a, b in clause_slices[:n_g2_q]]
        v1_clauses = [emb["clauses"][a:b] for a, b in clause_slices[n_g2_q:]]

        # Select best query prompt mode strictly on dev (first 500 of g2_queries)!
        dev_sub_q = [q for q in g2_queries if q["split"] == "dev"]
        dev_idx = [i for i, q in enumerate(g2_queries) if q["split"] == "dev"]
        _, dev_modes = build_shortlist_rows(
            dev_sub_q,
            emb["para_default"][:n_g2_q][dev_idx],
            emb["para_retr"][:n_g2_q][dev_idx],
            [g2_clauses[i] for i in dev_idx],
            g2_vids,
            g2_vid_emb,
            cfg.retriever.topk,
            mode="para_retr_plus_clause",
        )
        best_mode = max(dev_modes.keys(), key=lambda m: (dev_modes[m]["R@1"], dev_modes[m]["R@16_top_k_ceiling"]))
        print(f"[{tag}] Dev prompt/pooling selection: best={best_mode} -> {dev_modes[best_mode]}", flush=True)

        g2_shortlist, _ = build_shortlist_rows(
            g2_queries, emb["para_default"][:n_g2_q], emb["para_retr"][:n_g2_q], g2_clauses,
            g2_vids, g2_vid_emb, cfg.retriever.topk, mode=best_mode,
        )
        for r, q in zip(g2_shortlist, g2_queries):
            r["split"] = q["split"]
            r["label_action"] = q["label_action"]
            r["label_clause"] = q["label_clause"]
            r["label_fragile"] = q["label_fragile"]

        v1_shortlist, v1_modes = build_shortlist_rows(
            val1_queries, emb["para_default"][n_g2_q:], emb["para_retr"][n_g2_q:], v1_clauses,
            val1_vids, v1_vid_emb, cfg.retriever.topk, mode=best_mode,
        )
        print(f"[{tag}] Full val_1 (4917x4917) Coarse ({best_mode}): {v1_modes[best_mode]}", flush=True)

        backbone_shortlists[tag] = {
            "dev": [r for r in g2_shortlist if r["split"] == "dev"],
            "calib": [r for r in g2_shortlist if r["split"] == "calib"],
            "val1": v1_shortlist,
        }
        coarse_ablations[tag] = {"selected_on_dev": best_mode, "dev_modes": dev_modes, "val1_modes": v1_modes}
        write_json(str(ab_dir / tag / "coarse_metrics.json"), coarse_ablations[tag])

    # =========================================================================
    # PHASE 2: Frozen LoRA-JEV Inference + Counterfactual Hypotheses (GPU 0)
    # =========================================================================
    choice1_dir = Path(work_path(cfg, "choice1_jev_grpo", ""))
    best_jev_dir = str(choice1_dir / "lora_jev_router" / "best")
    best_grpo_dir = str(choice1_dir / "clause_grpo_3b" / "best")

    # Reuse V2 blind counterfactuals directly from Stage 17!
    s17_hyps = {
        h["qid"]: h["v2_blind"]
        for h in read_jsonl(work_path(cfg, "val1_full_4917", "all_hyps_4917.jsonl"))
    }

    dev_device = torch.device(args.device)
    tok_jev, model_jev = load_router(cfg.router.base_model, adapter=best_jev_dir, device=args.device, train=False)
    fmt_jev = ClauseJevFormatter(tok_jev, max_len=cfg.router.max_len)

    router_preds = {}
    for tag, _, _ in BACKBONES:
        router_preds[tag] = {}
        for sp in ("dev", "calib", "val1"):
            rows_sp = backbone_shortlists[tag][sp]
            lp = predict_clause_jev(model_jev, fmt_jev, rows_sp, dev_device, 24, 0.05, cfg.retriever.stat_k)
            with model_jev.disable_adapter():
                zp = predict_clause_jev(model_jev, fmt_jev, rows_sp, dev_device, 24, 0.05, cfg.retriever.stat_k)
            router_preds[tag][sp] = {"lora": lp, "zs": zp}
            cb = lp["clause"].argmax(axis=1)
            fb = lp["fragile"].argmax(axis=1)
            for idx, r in enumerate(rows_sp):
                r["pred_clause_bin"] = CLAUSE_BINS[int(cb[idx])]
                r["pred_clause_idx"] = resolve_predicted_clause_idx(r, int(cb[idx]))
                r["pred_fragile"] = ACTIVE_FRAGILE_TYPES[int(fb[idx])]
                r["target_clause_idx"] = r["pred_clause_idx"]
                r["fragile"] = r["pred_fragile"]

    del model_jev, tok_jev
    gc.collect()
    torch.cuda.empty_cache()

    # Deduplicate (qid_text, clauses, target_clause_idx, fragile) across 2B & 8B so we generate each unique prompt ONCE!
    hyps_cache_file = ab_dir / "clause_hyps_2b_8b.json"
    if hyps_cache_file.is_file():
        clause_hyps_lookup = read_json(str(hyps_cache_file))
    else:
        unique_specs = {}
        for tag, _, _ in BACKBONES:
            for sp in ("dev", "calib", "val1"):
                for r in backbone_shortlists[tag][sp]:
                    key = f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"
                    if key not in unique_specs:
                        unique_specs[key] = r

        spec_keys = list(unique_specs.keys())
        spec_rows = [unique_specs[k] for k in spec_keys]
        print(f"[Phase 2] Generating V3 (ZS) & V4 (GRPO) clause counterfactuals for {len(spec_rows)} unique (query, clause, fragile) tuples...", flush=True)

        nli = make_nli(cfg)
        trainer = ClauseCFGRPOTrainer(cfg, verifier=None, nli=nli, out_dir=str(ab_dir / "_tmp_grpo"))
        v3_list = trainer.generate_spliced_greedy(spec_rows, batch_size=24, disable_lora=True)
        set_peft_model_state_dict(trainer.model, load_file(os.path.join(best_grpo_dir, "adapter_model.safetensors")))
        v4_list = trainer.generate_spliced_greedy(spec_rows, batch_size=24, disable_lora=False)

        del trainer, nli
        gc.collect()
        torch.cuda.empty_cache()

        clause_hyps_lookup = {
            k: {"v3": h3, "v4": h4} for k, h3, h4 in zip(spec_keys, v3_list, v4_list)
        }
        write_json(str(hyps_cache_file), clause_hyps_lookup)

    # =========================================================================
    # PHASE 3: Global Deduplicated VLM Verification Across 2B & 8B Shortlists
    # =========================================================================
    vlm_cache = GlobalVLMCache(ab_dir / "global_vlm_cache.jsonl")
    vlm_cache.seed_from_existing_runs(cfg)

    yes_needed: set[tuple[str, str]] = set()
    fc_needed: set[tuple[str, tuple[str, ...], str]] = set()
    k_deep = cfg.rerank.k_deep

    for tag, _, _ in BACKBONES:
        for sp in ("dev", "calib", "val1"):
            for r in backbone_shortlists[tag][sp]:
                qtext = r["text"]
                key = f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"
                h_v3 = clause_hyps_lookup[key]["v3"]
                h_v4 = clause_hyps_lookup[key]["v4"]
                h_v2 = s17_hyps.get(r["qid"], []) if sp == "val1" else []
                for vid in r["cands"][:k_deep]:
                    yes_needed.add((qtext, vid))
                    if h_v4:
                        fc_needed.add((qtext, tuple(h_v4), vid))
                    if sp == "val1":
                        if h_v2:
                            fc_needed.add((qtext, tuple(h_v2), vid))
                        if h_v3:
                            fc_needed.add((qtext, tuple(h_v3), vid))

    need_server = any(x not in vlm_cache.yes for x in yes_needed) or any(x not in vlm_cache.fc for x in fc_needed)
    vlm_proc, vlm_log = None, None
    if args.autostart_vlm and need_server:
        vlm_proc, vlm_log = _start_vlm_server(cfg.vlm.model, args.vlm_port, str(ab_dir / "vlm_server.log"), args.vlm_gpu)
        _wait_vlm_ready(vlm_proc, args.vlm_port)

    try:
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
    # PHASE 4: Leak-Free Calibration (Dev/Calib) & Full 4,917 Evaluation
    # =========================================================================
    def _populate_scores(rows_sp: list[dict], is_val1: bool):
        for r in rows_sp:
            qtext = r["text"]
            key = f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"
            h3 = clause_hyps_lookup[key]["v3"]
            h4 = clause_hyps_lookup[key]["v4"]
            h2 = s17_hyps.get(r["qid"], []) if is_val1 else []
            ylo = [vlm_cache.yes[(qtext, v)] for v in r["cands"][:k_deep]]
            yp = [float(1.0 / (1.0 + math.exp(-max(min(x, 60.0), -60.0)))) for x in ylo]
            r["yes_log_odds"] = ylo
            r["light_scores"] = yp
            r["h_v4"] = h4
            r["v4_fc_scores"] = [
                vlm_cache.fc[(qtext, tuple(h4), v)] if h4 else yp[j]
                for j, v in enumerate(r["cands"][:k_deep])
            ]
            if is_val1:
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

    s17_res = read_json(work_path(cfg, "val1_full_4917", "final_val1_full_4917_results.json"))
    tier_results = {"clip4clip_vit_b32_150m": s17_res}

    for tag, _, _ in BACKBONES:
        dev_r = backbone_shortlists[tag]["dev"]
        cal_r = backbone_shortlists[tag]["calib"]
        val_r = backbone_shortlists[tag]["val1"]
        _populate_scores(dev_r, is_val1=False)
        _populate_scores(cal_r, is_val1=False)
        _populate_scores(val_r, is_val1=True)

        # Recompute exact 3-path oracle action labels on dev & calib for this backbone!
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

        # Tune fusion weights strictly on dev (n=500) — allowing lower beta grid too since 2B/8B coarse is strong!
        best_dir_cfg = (-1.0, 0.5)
        for b in [0.25, 0.35, 0.45, 0.50, 0.60, 0.70, 0.80, 0.85, 0.95]:
            hits = [
                rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=b, gamma_yes=0.0, use_light_evidence=False), r["gt_rank"]) == 1
                for r in dev_r
            ]
            if float(np.mean(hits)) > best_dir_cfg[0]:
                best_dir_cfg = (float(np.mean(hits)), b)

        best_jnt_cfg = (-1.0, 0.5, 0.3)
        for b in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]:
            for g in [0.0, 0.20, 0.35, 0.50]:
                hits = [
                    rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=b, gamma_yes=g, use_light_evidence=True), r["gt_rank"]) == 1
                    for r in dev_r
                ]
                if float(np.mean(hits)) > best_jnt_cfg[0]:
                    best_jnt_cfg = (float(np.mean(hits)), b, g)

        dbeta = best_dir_cfg[1]
        jbeta, jgamma = best_jnt_cfg[1], best_jnt_cfg[2]

        # Also fit margin-preserving raw-cosine + clipped log-odds fusion strictly on dev (n=500),
        # avoiding per-query minmax_1d distortion when strong MLLM retrievers have tight/wide score gaps.
        def _logit_clip(probs, lo: float = -8.0, hi: float = 8.0) -> np.ndarray:
            p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
            return np.clip(np.log(p / (1.0 - p)), lo, hi)

        best_pm_dir = (-1.0, 20.0, 0.35)
        for wc in [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]:
            for wf in [0.15, 0.20, 0.35, 0.50, 0.70, 1.0]:
                hits = [
                    r["cands"][int(np.argmax(wc * np.asarray(r["scores"][:k_deep]) + wf * _logit_clip(r["v4_fc_scores"][:k_deep])))] == r["gt"]
                    for r in dev_r
                ]
                if float(np.mean(hits)) > best_pm_dir[0]:
                    best_pm_dir = (float(np.mean(hits)), wc, wf)

        best_pm_jnt = (-1.0, 20.0, 0.35, 0.20)
        for wc in [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]:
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
        print(f"[{tag}] Frozen dev fusion config: {fusion_cfg}", flush=True)

        base_ranks = [r["gt_rank"] for r in val_r]
        coarse_sum = {
            **retrieval_metrics(base_ranks),
            "R@16_top_k_ceiling": float(100.0 * np.mean([rk <= k_deep for rk in base_ranks])),
        }

        def _pm_rank(r: dict, sc_arr: np.ndarray) -> int:
            order = np.argsort(-sc_arr, kind="stable")
            ranked = [r["cands"][i] for i in order] + list(r["cands"][k_deep:])
            return rank_of_gt(r["gt"], ranked, r["gt_rank"])

        def _eval_v(fc_key: str, h_key: str, use_joint: bool = False):
            fc_l = [r[fc_key] for r in val_r]
            h_l = [r[h_key] for r in val_r]
            r07 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], sc, 0.7)) for r, sc in zip(val_r, fc_l)]
            r10 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], sc, 1.0)) for r, sc in zip(val_r, fc_l)]
            if use_joint:
                rcal = [
                    rank_of_gt(r["gt"], score_deep_candidates(r, sc, 16, beta=jbeta, gamma_yes=jgamma, use_light_evidence=True), r["gt_rank"])
                    for r, sc in zip(val_r, fc_l)
                ]
                rpm = [
                    _pm_rank(
                        r,
                        pm_wc_j * np.asarray(r["scores"][:k_deep])
                        + pm_wf_j * _logit_clip(sc[:k_deep])
                        + pm_wy_j * np.clip(np.asarray(r["yes_log_odds"][:k_deep], dtype=np.float64), -8.0, 8.0),
                    )
                    for r, sc in zip(val_r, fc_l)
                ]
                cpq = 16.0 + sum((cfg.vlm.n_perm if h else 0) * len(r["cands"][:16]) for r, h in zip(val_r, h_l)) / len(val_r)
            else:
                rcal = [
                    rank_of_gt(r["gt"], score_deep_candidates(r, sc, 16, beta=dbeta, gamma_yes=0.0, use_light_evidence=False), r["gt_rank"])
                    for r, sc in zip(val_r, fc_l)
                ]
                rpm = [
                    _pm_rank(r, pm_wc_d * np.asarray(r["scores"][:k_deep]) + pm_wf_d * _logit_clip(sc[:k_deep]))
                    for r, sc in zip(val_r, fc_l)
                ]
                cpq = sum((cfg.vlm.n_perm if h else 1) * len(r["cands"][:16]) for r, h in zip(val_r, h_l)) / len(val_r)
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

        ry_07 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["light_scores"], 0.7)) for r in val_r]
        ry_10 = [new_gt_rank(r, rerank_topk(r["cands"], r["scores"], r["yes_log_odds"], 1.0)) for r in val_r]
        ry_cal = [
            rank_of_gt(
                r["gt"],
                [r["cands"][i] for i in np.argsort(-(dbeta * minmax_1d(r["yes_log_odds"][:16]) + (1.0 - dbeta) * minmax_1d(r["scores"][:16])), kind="stable")] + list(r["cands"][16:]),
                r["gt_rank"],
            )
            for r in val_r
        ]
        ry_pm = [
            _pm_rank(
                r,
                pm_wc_d * np.asarray(r["scores"][:k_deep])
                + pm_wf_d * np.clip(np.asarray(r["yes_log_odds"][:k_deep], dtype=np.float64), -8.0, 8.0),
            )
            for r in val_r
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
            "V3_zeroshot_3b_plus_jev_clause": {k: v for k, v in v3.items() if not k.startswith("_")},
            "V4_grpo_3b_plus_jev_clause": {k: v for k, v in v4.items() if not k.startswith("_")},
            "V5_calibrated_light_plus_grpo_cf": {k: v for k, v in v5.items() if not k.startswith("_")},
            "bootstrap_significance": {
                "V4_vs_V0_cal": s16.paired_bootstrap_r1(np.asarray(v4["_cal"]) == 1, np.asarray(base_ranks) == 1),
                "V5_vs_V0_cal": s16.paired_bootstrap_r1(np.asarray(v5["_cal"]) == 1, np.asarray(base_ranks) == 1),
                "V4_vs_V1_cal": s16.paired_bootstrap_r1(np.asarray(v4["_cal"]) == 1, np.asarray(ry_cal) == 1),
                "V5_vs_V1_cal": s16.paired_bootstrap_r1(np.asarray(v5["_cal"]) == 1, np.asarray(ry_cal) == 1),
                "V4_vs_V2_cal": s16.paired_bootstrap_r1(np.asarray(v4["_cal"]) == 1, np.asarray(v2["_cal"]) == 1),
                "V5_vs_V2_cal": s16.paired_bootstrap_r1(np.asarray(v5["_cal"]) == 1, np.asarray(v2["_cal"]) == 1),
                "V4_vs_V3_cal": s16.paired_bootstrap_r1(np.asarray(v4["_cal"]) == 1, np.asarray(v3["_cal"]) == 1),
                "V4_vs_V2_pure10": s16.paired_bootstrap_r1(np.asarray(v4["_p10"]) == 1, np.asarray(v2["_p10"]) == 1),
                "V4_vs_V0_pm": s16.paired_bootstrap_r1(np.asarray(v4["_pm"]) == 1, np.asarray(base_ranks) == 1),
                "V5_vs_V0_pm": s16.paired_bootstrap_r1(np.asarray(v5["_pm"]) == 1, np.asarray(base_ranks) == 1),
                "V4_vs_V1_pm": s16.paired_bootstrap_r1(np.asarray(v4["_pm"]) == 1, np.asarray(ry_pm) == 1),
                "V5_vs_V1_pm": s16.paired_bootstrap_r1(np.asarray(v5["_pm"]) == 1, np.asarray(ry_pm) == 1),
                "V4_vs_V2_pm": s16.paired_bootstrap_r1(np.asarray(v4["_pm"]) == 1, np.asarray(v2["_pm"]) == 1),
                "V5_vs_V2_pm": s16.paired_bootstrap_r1(np.asarray(v5["_pm"]) == 1, np.asarray(v2["_pm"]) == 1),
                "V4_vs_V3_pm": s16.paired_bootstrap_r1(np.asarray(v4["_pm"]) == 1, np.asarray(v3["_pm"]) == 1),
            },
        }

        # Routing & NP-CRC evaluation calibrated strictly on cal_r
        ca_labels, _, _ = extract_anet_labels(cal_r)
        cal_lora_lg = router_preds[tag]["calib"]["lora"]["action"]
        val_lora_lg = router_preds[tag]["val1"]["lora"]["action"]
        cal_zs_lg = router_preds[tag]["calib"]["zs"]["action"]
        val_zs_lg = router_preds[tag]["val1"]["zs"]["action"]
        t_lora, _ = fit_temperature(cal_lora_lg, ca_labels)
        t_zs, _ = fit_temperature(cal_zs_lg, ca_labels)

        mlp_pred = s16.train_mlp_router(train_rows_150m, dev_r, seed=cfg.seed, device=args.device)
        mlp_cal_lg = mlp_pred(cal_r)
        mlp_val_lg = mlp_pred(val_r)
        t_mlp, _ = fit_temperature(mlp_cal_lg, ca_labels)

        s16.BUDGET_GRID = [cpq * len(val_r) for cpq in CALLS_PER_QUERY_GRID]
        cal_v4_fc = [r["v4_fc_scores"] for r in cal_r]
        val_v4_fc = [r["v4_fc_scores"] for r in val_r]

        rout_ab = {
            "margin_threshold": s16.evaluate_router_suite(
                "margin_threshold", s16.margin_pseudo_probs(cal_r, cal_r), s16.margin_pseudo_probs(val_r, cal_r),
                cal_r, cal_v4_fc, val_r, val_v4_fc, dbeta,
            ),
            "score_mlp": s16.evaluate_router_suite(
                "score_mlp", softmax_np(mlp_cal_lg / t_mlp), softmax_np(mlp_val_lg / t_mlp),
                cal_r, cal_v4_fc, val_r, val_v4_fc, dbeta,
            ),
            "zeroshot_jev": s16.evaluate_router_suite(
                "zeroshot_jev", softmax_np(cal_zs_lg / t_zs), softmax_np(val_zs_lg / t_zs),
                cal_r, cal_v4_fc, val_r, val_v4_fc, dbeta,
            ),
            "lora_jev_calibrated": s16.evaluate_router_suite(
                "lora_jev_calibrated", softmax_np(cal_lora_lg / t_lora), softmax_np(val_lora_lg / t_lora),
                cal_r, cal_v4_fc, val_r, val_v4_fc, dbeta,
            ),
        }

        tier_results[tag] = {
            "backbone": tag,
            "coarse_prompt_ablation": coarse_ablations[tag],
            "dev_frozen_fusion": fusion_cfg,
            "verification_ablation": verif_ab,
            "routing_ablation": rout_ab,
        }
        print(
            f"\n[{tag}] SUMMARY (val_1 4,917): Coarse={coarse_sum['R@1']:.2f}% (R@16={coarse_sum['R@16_top_k_ceiling']:.2f}%) | "
            f"YesNo_pure={verif_ab['V1_yesno_top16']['pure_vlm_beta10']['new']['R@1']:.2f}% (HFR={verif_ab['V1_yesno_top16']['pure_vlm_beta10']['flips']['HFR']:.2f}%) | "
            f"ZS_Blind_cal={verif_ab['V2_zeroshot_3b_blind_cf']['calibrated_log_odds']['new']['R@1']:.2f}% | "
            f"GRPO_V4_cal={verif_ab['V4_grpo_3b_plus_jev_clause']['calibrated_log_odds']['new']['R@1']:.2f}% | "
            f"Joint_V5_cal={verif_ab['V5_calibrated_light_plus_grpo_cf']['calibrated_log_odds']['new']['R@1']:.2f}%",
            flush=True,
        )

    out_path = ab_dir / "final_backbone_ablation_4917.json"
    write_json(str(out_path), tier_results)
    print(f"\nSaved complete 150M -> 2B -> 8B backbone scaling results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
