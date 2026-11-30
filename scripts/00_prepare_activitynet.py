"""Convert ActivityNet Captions into the unified CVR paragraph-to-video format.

Guarantees zero gallery leakage:
- ``train`` split comes strictly from ``clip/train.json`` (10,009 videos).
- ``test`` split comes strictly from ``clip/val_1.json`` (default fixed 1,000-video benchmark,
  plus ``val1_full`` 4,917-video manifest saved alongside for full-scale evaluation).
- ``val_2.json`` (which shares videos with ``val_1.json``) is never mixed into train/dev/calib.

Preserves sentence-level ``clauses`` and ``timestamps`` on every query row for
clause-targeted JEV routing and counterfactual generation.
"""
import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cvr.utils import add_common_args, load_config, read_json, write_json, write_jsonl


def _clean_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if text and text[-1] not in ".!?":
        text += "."
    return text


def _build_entry(vid: str, item: dict, qid: str) -> dict:
    clauses = [_clean_sentence(s) for s in item.get("sentences", []) if (s or "").strip()]
    paragraph = " ".join(clauses)
    return {
        "qid": qid,
        "text": paragraph,
        "video_id": vid,
        "clauses": clauses,
        "timestamps": item.get("timestamps", []),
        "duration": float(item.get("duration", 0.0)),
    }


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--anet_root", default="data/activitynet_captions")
    ap.add_argument("--test_size", type=int, default=1000, help="0 = use all 4,917 val_1 videos")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    rng = random.Random(cfg.seed)

    video_dir = os.path.join(args.anet_root, "videos")
    video_map = {}
    for fname in sorted(os.listdir(video_dir)):
        fpath = os.path.join(video_dir, fname)
        if os.path.isfile(fpath):
            stem, _ = os.path.splitext(fname)
            video_map[stem] = os.path.abspath(fpath)

    train_raw = read_json(os.path.join(args.anet_root, "clip", "train.json"))
    val1_raw = read_json(os.path.join(args.anet_root, "clip", "val_1.json"))

    overlap = set(train_raw.keys()) & set(val1_raw.keys())
    if overlap:
        raise ValueError(f"Leakage detected between train and val_1: {len(overlap)} shared videos")

    train_ids = sorted(vid for vid in train_raw.keys() if vid in video_map)
    val1_all_ids = sorted(vid for vid in val1_raw.keys() if vid in video_map)
    if len(train_ids) != len(train_raw) or len(val1_all_ids) != len(val1_raw):
        raise FileNotFoundError(
            f"Missing videos on disk: train {len(train_ids)}/{len(train_raw)}, val_1 {len(val1_all_ids)}/{len(val1_raw)}"
        )

    if args.test_size and args.test_size < len(val1_all_ids):
        test_ids = sorted(rng.sample(val1_all_ids, args.test_size))
    else:
        test_ids = val1_all_ids

    videos = []
    for split, ids in (("train", train_ids), ("test", test_ids)):
        for vid in ids:
            videos.append({"video_id": vid, "path": video_map[vid], "split": split})

    videos_val1_full = [{"video_id": vid, "path": video_map[vid], "split": "val1_full"} for vid in val1_all_ids]

    captions = {}
    train_q = []
    for i, vid in enumerate(train_ids):
        q = _build_entry(vid, train_raw[vid], f"train_{i:05d}")
        captions[vid] = [q["text"]] + q["clauses"]
        train_q.append(q)

    test_q = []
    for i, vid in enumerate(test_ids):
        q = _build_entry(vid, val1_raw[vid], f"test_{i:04d}")
        captions[vid] = [q["text"]]
        test_q.append(q)

    val1_full_q = [_build_entry(vid, val1_raw[vid], f"val1_{i:04d}") for i, vid in enumerate(val1_all_ids)]

    out_dir = cfg.paths.data_dir
    write_jsonl(os.path.join(out_dir, "videos.jsonl"), videos)
    write_jsonl(os.path.join(out_dir, "videos_val1_full.jsonl"), videos_val1_full)
    write_json(os.path.join(out_dir, "captions.json"), captions)
    write_jsonl(os.path.join(out_dir, "queries_train.jsonl"), train_q)
    write_jsonl(os.path.join(out_dir, "queries_test.jsonl"), test_q)
    write_jsonl(os.path.join(out_dir, "queries_val1_full.jsonl"), val1_full_q)

    avg_words = sum(len(q["text"].split()) for q in test_q) / max(len(test_q), 1)
    avg_clauses = sum(len(q["clauses"]) for q in test_q) / max(len(test_q), 1)
    multi_clause = sum(len(q["clauses"]) >= 2 for q in test_q)
    print(
        f"Prepared ActivityNet CVR at {out_dir}: "
        f"train={len(train_q)} test={len(test_q)} (val1_full={len(val1_full_q)}) | "
        f"test avg_words={avg_words:.1f}, avg_clauses={avg_clauses:.2f}, multi_clause={multi_clause}/{len(test_q)}"
    )


if __name__ == "__main__":
    main()
