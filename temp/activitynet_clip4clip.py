"""Compute CLIP4Clip paragraph-to-video similarities from extracted frames for ActivityNet.

Handles multi-sentence paragraphs (~50 words, 3-4 clauses) without CLIP's 77-token
truncation bottleneck by combining:
1. Full-paragraph CLIP4Clip text embedding (up to full 77-token context length), and
2. Clause-level CLIP4Clip text embeddings (mean-pooled across all event sentences).
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
MSRVTT_SOURCE = ROOT / "data/msrvtt/source"
UPSTREAM = MSRVTT_SOURCE / "clip4clip"
sys.path[:0] = [str(ROOT), str(UPSTREAM), str(MSRVTT_SOURCE / "python-deps")]

from cvr.data import load_frame_paths
from cvr.retriever import rank_topk
from cvr.utils import add_common_args, load_config, read_jsonl, work_path, write_json, write_jsonl
from modules.modeling import CLIP4Clip
from modules.module_cross import CrossConfig
from modules.tokenization_clip import SimpleTokenizer

MAX_WORDS = 77
MAX_FRAMES = 12


class ExtractedFrameGallery(Dataset):
    def __init__(self, video_ids, frames_dir: str, n_frames: int = MAX_FRAMES):
        self.video_ids = list(video_ids)
        self.frames_dir = frames_dir
        self.n_frames = n_frames
        self.transform = Compose([
            Resize(224, interpolation=Image.BICUBIC),
            CenterCrop(224),
            lambda im: im.convert("RGB"),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid = self.video_ids[idx]
        paths = load_frame_paths(self.frames_dir, vid, self.n_frames)
        if not paths:
            raise FileNotFoundError(f"No extracted frames found for {vid} in {self.frames_dir}")
        imgs = torch.stack([self.transform(Image.open(p)) for p in paths])
        count = len(imgs)
        padded = torch.zeros((self.n_frames, 3, 224, 224), dtype=imgs.dtype)
        padded[:count] = imgs
        mask = torch.arange(self.n_frames) < count
        return padded, mask


def load_clip4clip(device: str):
    weights = torch.load(MSRVTT_SOURCE / "qbnorm_clip4clip_msrvtt_7k.bin", weights_only=True, map_location="cpu")
    clip_weights = {k.removeprefix("clip."): v for k, v in weights.items() if k.startswith("clip.")}
    config = CrossConfig(str(UPSTREAM / "modules/cross-base/cross_config.json"))
    task = SimpleNamespace(
        max_words=MAX_WORDS, max_frames=MAX_FRAMES, local_rank=0,
        loose_type=True, sim_header="meanP", linear_patch="2d",
    )
    model = CLIP4Clip(config, clip_weights, task)
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device)


def tokenize_texts(tokenizer: SimpleTokenizer, texts, max_words: int = MAX_WORDS) -> torch.Tensor:
    out = torch.zeros((len(texts), max_words), dtype=torch.long)
    sot = tokenizer.encoder["<|startoftext|>"]
    eot = tokenizer.encoder["<|endoftext|>"]
    for i, text in enumerate(texts):
        ids = [sot] + tokenizer.encode(text)[: max_words - 2] + [eot]
        out[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


@torch.inference_mode()
def encode_strings(model, tokenizer: SimpleTokenizer, texts, device: str, batch_size: int = 128) -> np.ndarray:
    ids = tokenize_texts(tokenizer, texts, MAX_WORDS)
    feats = []
    for batch in ids.split(batch_size):
        emb = model.clip.encode_text(batch.to(device)).float()
        emb = torch.nn.functional.normalize(emb, dim=-1)
        feats.append(emb.cpu().numpy())
    return np.concatenate(feats, axis=0)


@torch.inference_mode()
def encode_gallery_frames(model, gallery_ids, frames_dir: str, device: str,
                          batch_size: int = 32, workers: int = 8) -> np.ndarray:
    ds = ExtractedFrameGallery(gallery_ids, frames_dir, MAX_FRAMES)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, pin_memory=True)
    frame_embs = []
    vid_embs = []
    for frames, mask in tqdm(loader, desc="CLIP4Clip encode gallery"):
        b = frames.size(0)
        mask_d = mask.to(device, non_blocking=True)
        flat = frames.to(device, non_blocking=True).flatten(0, 1)
        visual = model.get_visual_output(flat, mask_d, shaped=True, video_frame=MAX_FRAMES).float()
        visual = torch.nn.functional.normalize(visual, dim=-1)
        frame_embs.append(visual.cpu().numpy())
        weights = mask_d.float().unsqueeze(-1)
        pooled = (visual * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        vid_embs.append(pooled.cpu().numpy())
    return np.concatenate(vid_embs, axis=0), np.concatenate(frame_embs, axis=0)


def eval_sim(sim: np.ndarray, queries, gallery_ids):
    gid_map = {g: i for i, g in enumerate(gallery_ids)}
    ranks = []
    for qi, q in enumerate(queries):
        order = np.argsort(-sim[qi], kind="stable")
        gi = gid_map[q["video_id"]]
        ranks.append(int(np.flatnonzero(order == gi)[0]) + 1)
    r = np.asarray(ranks)
    return {
        "R@1": float(100 * (r <= 1).mean()),
        "R@5": float(100 * (r <= 5).mean()),
        "R@10": float(100 * (r <= 10).mean()),
        "R@16": float(100 * (r <= 16).mean()),
        "MdR": float(np.median(r)),
        "MnR": float(r.mean()),
    }


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", choices=["para_clause", "clause_frame_max", "para77", "clause_mean"],
                    default="clause_frame_max")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    d = cfg.paths.data_dir
    queries = read_jsonl(os.path.join(d, f"queries_{args.split}.jsonl"))
    gallery_ids = [v["video_id"] for v in read_jsonl(os.path.join(d, "videos.jsonl")) if v["split"] == args.split]

    model = load_clip4clip(args.device)
    tokenizer = SimpleTokenizer()

    vid_emb, frame_emb = encode_gallery_frames(
        model, gallery_ids, cfg.paths.frames_dir, args.device, args.batch_size, args.workers
    )
    para_emb = encode_strings(model, tokenizer, [q["text"] for q in queries], args.device)

    flat_clauses, owners = [], []
    for qi, q in enumerate(queries):
        clauses = q.get("clauses") or [q["text"]]
        for c in clauses:
            flat_clauses.append(c)
            owners.append(qi)
    clause_raw = encode_strings(model, tokenizer, flat_clauses, args.device)

    clause_mean = np.zeros_like(para_emb)
    sim_clause_frame = np.zeros((len(queries), len(gallery_ids)), dtype=np.float32)
    ptr = 0
    for qi, q in enumerate(queries):
        n_c = len(q.get("clauses") or [q["text"]])
        ce = clause_raw[ptr: ptr + n_c]
        ptr += n_c
        cm = ce.mean(axis=0)
        cm /= np.linalg.norm(cm) + 1e-12
        clause_mean[qi] = cm
        # Fine-grained event-to-frame alignment: each event clause matches its best video frame, averaged over clauses
        cf_sim = np.einsum("cd,gfd->cgf", ce, frame_emb).max(axis=-1).mean(axis=0)
        sim_clause_frame[qi] = cf_sim

    para_clause = 0.5 * para_emb + 0.5 * clause_mean
    para_clause /= np.linalg.norm(para_clause, axis=-1, keepdims=True) + 1e-12

    sims = {
        "para77": para_emb @ vid_emb.T,
        "clause_mean": clause_mean @ vid_emb.T,
        "para_clause": para_clause @ vid_emb.T,
        "clause_frame_max": 0.5 * (para_clause @ vid_emb.T) + 0.5 * sim_clause_frame,
    }
    report = {name: eval_sim(s, queries, gallery_ids) for name, s in sims.items()}
    for name, m in report.items():
        print(f"[{name}] R@1={m['R@1']:.2f}% R@5={m['R@5']:.2f}% R@10={m['R@10']:.2f}% "
              f"R@16={m['R@16']:.2f}% MdR={m['MdR']:.1f}")

    chosen_sim = sims[args.mode]
    np.save(work_path(cfg, "retrieval", f"sim_{args.split}_{args.mode}.npy"), chosen_sim)
    np.save(work_path(cfg, "retrieval", f"video_emb_{args.split}.npy"), vid_emb)
    np.save(work_path(cfg, "retrieval", f"frame_emb_{args.split}.npy"), frame_emb)
    write_json(work_path(cfg, "retrieval", f"coarse_ablation_{args.split}.json"),
               {"chosen_mode": args.mode, "modes": report})

    rows = rank_topk(chosen_sim, queries, gallery_ids, cfg.retriever.topk)
    query_meta = {q["qid"]: q for q in queries}
    for row in rows:
        q = query_meta[row["qid"]]
        row["clauses"] = q.get("clauses", [])
        row["timestamps"] = q.get("timestamps", [])
        row["duration"] = q.get("duration", 0.0)
    out = work_path(cfg, "retrieval", f"{args.split}.jsonl")
    write_jsonl(out, rows)
    print(f"Saved {len(rows)} retrieval rows ({args.mode}) -> {out}")


if __name__ == "__main__":
    main()
