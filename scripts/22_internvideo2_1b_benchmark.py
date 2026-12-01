"""Stage 22: Official InternVideo2-1B (16-Frame) Dual-Dataset Controlled Reranking Benchmark.

Evaluates on BLiM's exact Stage-1 retriever family — OpenGVLab InternVideo2-Stage2_1B-224p-f4
interpolated to 16 frames — on BOTH benchmarks under strict zero-leakage protocols:
  1. MSR-VTT 1K-A (1,000 queries x 1,000 videos, plus Gallery-8 500 dev + 500 calib)
  2. ActivityNet Captions val_1 Full (4,917 queries x 4,917 videos, plus Gallery-2 500 dev + 500 calib)

Compared Methods on the Identical InternVideo2-1B (16f) Top-16 Shortlist:
  - V0: InternVideo2-1B Stage-1 Coarse (16f dual-encoder cosine)
  - InternVideo2-Stage2 Native ITM (ECCV 2024 official 5-layer cross-attention ITM head)
  - LamRA-Pointwise / Binary ITM (ICML'23 / CVPR'25, 16f Qwen3-VL-8B)
  - LamRA-Listwise Sliding-Window (EMNLP'23 RankGPT / CVPR'25 LamRA-Rank, 16f Qwen3-VL-8B)
  - QLE Unidirectional Generative Likelihood (16f Qwen3-VL-8B)
  - BLiM^- (QLE + CPN, ICCV 2025 Highlight frozen-MLLM reranker on its native InternVideo2-1B stage-1!)
  - Ours (V4 GRPO / V5 Witness / Calibrated LoRA-JEV Routing + NP-CRC / V5 + BLiM^- CPN Hybrid)

Maximizes cache reuse by seeding from all existing 16-frame Yes/No, GRPO-FC, and QLE/Prior caches.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import importlib.machinery
import importlib.util
import json
import math
import os
import subprocess
import sys
import types
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path("/media/omnisky/11D1C4300244251B1/xlm/ChildVedio")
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

IV2_ROOT = Path("/media/omnisky/11D1C4300244251B1/xlm/model/InternVideo2-Stage2_1B-224p-f4")
IV2_CODE_DIR = IV2_ROOT / "InternVideo2-Stage2_6B"
VLM_MODEL_PATH = "/media/omnisky/11D1C4300244251B1/xlm/model/Qwen3-VL-8B-Instruct-FP8"
N_FRAMES = 16

sys.path[:0] = [
    str(ROOT),
    str(ROOT / "data/models/router-python-deps"),
    str(ROOT / "data/msrvtt/source/python-deps"),
]


def _gpu_env(gpu_index: int) -> dict[str, str]:
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = uuid
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return env


def _load_internvideo2_1b(device, n_frames: int = 16, max_txt_l: int = 64):
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer
    import transformers.modeling_utils as _mu
    import transformers.pytorch_utils as _pu
    import transformers.tokenization_utils as _tu

    for _fn in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(_mu, _fn) and hasattr(_pu, _fn):
            setattr(_mu, _fn, getattr(_pu, _fn))
    if not hasattr(_mu, "apply_chunking_to_forward"):
        _mu.apply_chunking_to_forward = lambda forward_fn, chunk_size, chunk_dim, *inp: forward_fn(*inp)
    if not hasattr(_mu, "find_pruneable_heads_and_indices"):
        _mu.find_pruneable_heads_and_indices = lambda h, n, hs, a: (set(), torch.arange(n * hs))
    if not hasattr(_mu, "prune_linear_layer"):
        _mu.prune_linear_layer = lambda layer, index, dim=0: layer

    if not hasattr(_tu, "_is_control"):
        _tu._is_control = lambda c: False if c in ("\t", "\n", "\r") else unicodedata.category(c).startswith("C")
    if not hasattr(_tu, "_is_whitespace"):
        _tu._is_whitespace = lambda c: True if c in (" ", "\t", "\n", "\r") else unicodedata.category(c) == "Zs"
    if not hasattr(_tu, "_is_punctuation"):
        def _is_punc(c):
            cp = ord(c)
            if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
                return True
            return unicodedata.category(c).startswith("P")
        _tu._is_punctuation = _is_punc

    if "timm" not in sys.modules:
        for mname in ("timm", "timm.models", "timm.models.layers"):
            mod = types.ModuleType(mname)
            mod.__spec__ = importlib.machinery.ModuleSpec(mname, None)
            sys.modules[mname] = mod

        class DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0):
                super().__init__()

            def forward(self, x):
                return x

        sys.modules["timm.models.layers"].DropPath = DropPath
        sys.modules["timm.models.layers"].to_2tuple = lambda x: x if isinstance(x, tuple) else (x, x)
        sys.modules["timm.models.layers"].trunc_normal_ = nn.init.trunc_normal_

    try:
        import flash_attn  # noqa: F401
    except ImportError:
        for mname in ("flash_attn", "flash_attn.flash_attn_interface", "flash_attn.bert_padding"):
            mod = types.ModuleType(mname)
            mod.__spec__ = importlib.machinery.ModuleSpec(mname, None)
            sys.modules[mname] = mod
        sys.modules["flash_attn.flash_attn_interface"].flash_attn_varlen_qkvpacked_func = None
        sys.modules["flash_attn.bert_padding"].unpad_input = None
        sys.modules["flash_attn.bert_padding"].pad_input = None

    if str(IV2_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(IV2_CODE_DIR))
    import modeling_internvideo2 as miv2

    cfg_dict = json.loads((IV2_CODE_DIR / "config.json").read_text())
    cfg_dict["model"]["vision_encoder"]["name"] = "pretrain_internvideo2_1b_patch14_224"
    cfg_dict["model"]["vision_encoder"]["d_model"] = 1408
    cfg_dict["model"]["vision_encoder"]["num_frames"] = n_frames
    cfg_dict["model"]["vision_encoder"]["use_checkpoint"] = False
    cfg_dict["model"]["vision_encoder"]["use_flash_attn"] = False
    cfg_dict["model"]["vision_encoder"]["use_fused_rmsnorm"] = False
    cfg_dict["model"]["vision_encoder"]["use_fused_mlp"] = False
    cfg_dict["model"]["text_encoder"]["config"] = str(IV2_CODE_DIR / "configs/config_bert_large.json")
    cfg_dict["model"]["text_encoder"]["pretrained"] = str(IV2_ROOT / "bert-large-uncased")
    cfg_dict["gradient_checkpointing"] = False
    cfg_dict["num_frames"] = n_frames
    cfg_dict["num_frames_test"] = n_frames
    cfg_dict["origin_num_frames"] = 4
    cfg_dict["max_txt_l"] = max_txt_l

    def _fast_build_bert(model_config, pretrain, checkpoint, encoder_width=None):
        bert_config = miv2.BertConfig.from_json_file(model_config.text_encoder.config)
        bert_config.encoder_width = model_config.vision_encoder.d_model if encoder_width is None else encoder_width
        bert_config.gradient_checkpointing = False
        bert_config.fusion_layer = model_config.text_encoder.fusion_layer
        return miv2.BertForMaskedLM(bert_config)

    miv2.build_bert = _fast_build_bert
    miv2.BertTokenizer = AutoTokenizer
    miv2.BertPreTrainedModel.all_tied_weights_keys = {}
    miv2.InternVideo2_Stage2.all_tied_weights_keys = {}
    if not hasattr(miv2.BertPreTrainedModel, "get_head_mask"):
        miv2.BertPreTrainedModel.get_head_mask = lambda self, head_mask, num_layers, is_attention_chunked=False: [None] * num_layers
    if not hasattr(miv2.BertPreTrainedModel, "invert_attention_mask"):
        def _inv_mask(self, enc_mask):
            ext = enc_mask[:, None, :, :] if enc_mask.dim() == 3 else enc_mask[:, None, None, :]
            ext = ext.to(dtype=self.dtype)
            return (1.0 - ext) * torch.finfo(self.dtype).min
        miv2.BertPreTrainedModel.invert_attention_mask = _inv_mask
    if not hasattr(miv2.BertPreTrainedModel, "get_extended_attention_mask"):
        def _ext_mask(self, att_mask, input_shape, device=None, dtype=None):
            dt = dtype or self.dtype
            ext = att_mask[:, None, :, :] if att_mask.dim() == 3 else att_mask[:, None, None, :]
            ext = ext.to(dtype=dt)
            return (1.0 - ext) * torch.finfo(dt).min
        miv2.BertPreTrainedModel.get_extended_attention_mask = _ext_mask

    hf_cfg = miv2.InternVideo2_Stage2_Config(**cfg_dict)
    model = miv2.InternVideo2_Stage2(config=hf_cfg, is_pretrain=True)
    model.itm_head = nn.Linear(1024, 2)
    model.temp = nn.Parameter(torch.ones([]) * 0.07)

    raw_sd = torch.load(IV2_ROOT / "InternVideo2-stage2_1b-224p-f4.pt", map_location="cpu")["module"]
    state_dict = {
        k.replace(".ls1.gamma", ".ls1.weight").replace(".ls2.gamma", ".ls2.weight"): v
        for k, v in raw_sd.items()
    }
    miv2.interpolate_pos_embed_internvideo2_new(state_dict, model.vision_encoder, orig_t_size=4)
    model.load_state_dict(state_dict, strict=True)

    # Use PyTorch SDPA for O(N) memory and 5x faster 16-frame ViT-1B inference (verified cos=0.999997)
    import torch.nn.functional as _F

    def _sdpa_attn(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.qk_normalization:
            B_, H_, N_, D_ = q.shape
            q = self.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
            k = self.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
        out = _F.scaled_dot_product_attention(q, k, v, scale=self.scale).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))

    miv2.Attention._naive_attn = _sdpa_attn
    return model.to(device, dtype=torch.bfloat16).eval()


def _tokenize_iv2_no_sep(tokenizer, texts: list[str], max_length: int, device):
    """Match OpenGVLab custom BertTokenizer.build_inputs_with_special_tokens: `[CLS] X` WITHOUT `[SEP]`."""
    tok_out = tokenizer(
        texts, padding="max_length", truncation=True, max_length=max_length + 1, return_tensors="pt"
    )
    sep_mask = tok_out.input_ids == tokenizer.sep_token_id
    tok_out.input_ids[sep_mask] = tokenizer.pad_token_id
    tok_out.attention_mask[sep_mask] = 0
    tok_out["input_ids"] = tok_out.input_ids[:, :max_length]
    tok_out["attention_mask"] = tok_out.attention_mask[:, :max_length]
    if "token_type_ids" in tok_out:
        tok_out["token_type_ids"] = tok_out.token_type_ids[:, :max_length]
    return tok_out.to(device)


# =============================================================================
# Worker A: Sharded Stage-1 Video/Text Embedding + Stage-2 Native ITM Scoring
# =============================================================================
def run_iv2_embed_worker(args) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from tqdm import tqdm
    from cvr.data import load_frame_paths
    from cvr.utils import read_json

    device = torch.device("cuda:0")
    out_dir = Path(args.worker_out_dir)
    manifest = read_json(str(out_dir / "iv2_manifest.json"))
    shard_id, n_shards = int(args.worker_shard), int(args.worker_n_shards)
    max_txt_l = int(manifest["max_txt_l"])
    model = _load_internvideo2_1b(device, n_frames=N_FRAMES, max_txt_l=max_txt_l)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3, 1, 1)

    def _load_vid_batch(vids: list[str]) -> torch.Tensor:
        arrs = []
        for vid in vids:
            paths = list(load_frame_paths(manifest["frames_dir"], vid, N_FRAMES))
            if len(paths) < N_FRAMES:
                paths = paths + [paths[-1]] * (N_FRAMES - len(paths))
            imgs = np.stack([
                np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0
                for p in paths
            ])
            arrs.append(np.transpose(imgs, (0, 3, 1, 2)))
        return torch.from_numpy((np.stack(arrs) - mean) / std).to(device, dtype=torch.bfloat16)

    if args.worker_mode == "embed":
        my_vids = manifest["video_ids"][shard_id::n_shards]
        vid_done = out_dir / f"vid_emb_shard{shard_id}.npy"
        if not vid_done.is_file():
            bs_v = 16
            chunks = []
            with torch.inference_mode():
                for i in tqdm(range(0, len(my_vids), bs_v), desc=f"IV2-1B embed shard{shard_id}"):
                    vt = _load_vid_batch(my_vids[i: i + bs_v])
                    _, pooled = model.encode_vision(vt, test=True)
                    vf = F.normalize(model.vision_proj(pooled).float(), dim=-1)
                    chunks.append(vf.cpu().numpy().astype(np.float32))
            np.save(vid_done, np.concatenate(chunks, axis=0))

        if shard_id == 0:
            for key_name, txts, mlen in [
                ("text_emb", manifest["texts"], max_txt_l),
                ("clause_emb", manifest.get("clauses", []), 64),
            ]:
                if not txts:
                    continue
                tdone = out_dir / f"{key_name}.npy"
                if tdone.is_file():
                    continue
                tchunks = []
                with torch.inference_mode():
                    for i in tqdm(range(0, len(txts), 128), desc=f"IV2-1B {key_name}"):
                        tok_out = _tokenize_iv2_no_sep(model.tokenizer, txts[i: i + 128], mlen, device)
                        _, pt = model.encode_text(tok_out)
                        tf = F.normalize(model.text_proj(pt).float(), dim=-1)
                        tchunks.append(tf.cpu().numpy().astype(np.float32))
                np.save(tdone, np.concatenate(tchunks, axis=0))
                np.save(out_dir / "temp_scale.npy", np.array([float(model.temp.item())], dtype=np.float32))

    elif args.worker_mode == "itm":
        # Score native Stage-2 ITM cross-attention head grouped by video_id!
        itm_jobs = read_json(str(out_dir / "itm_jobs.json"))
        all_vids_sorted = sorted(itm_jobs.keys())
        my_vids = all_vids_sorted[shard_id::n_shards]
        out_jsonl = out_dir / f"itm_scores_shard{shard_id}.jsonl"
        done_pairs = set()
        if out_jsonl.is_file():
            for line in out_jsonl.open("r", encoding="utf-8"):
                r = json.loads(line)
                done_pairs.add((r["q"], r["v"]))

        # Pre-encode all unique queries once through layers 0..18!
        unique_qs = sorted({q for v in my_vids for q in itm_jobs[v] if (q, v) not in done_pairs})
        if not unique_qs:
            return
        q_to_layer18 = {}
        with torch.inference_mode():
            for i in range(0, len(unique_qs), 128):
                sub_q = unique_qs[i: i + 128]
                tok_out = _tokenize_iv2_no_sep(model.tokenizer, sub_q, max_txt_l, device)
                t_emb, _ = model.encode_text(tok_out)
                for j, qstr in enumerate(sub_q):
                    q_to_layer18[qstr] = (t_emb[j].detach(), tok_out.attention_mask[j].detach())

            with out_jsonl.open("a", encoding="utf-8") as f:
                for vid in tqdm(my_vids, desc=f"IV2-1B ITM shard{shard_id}"):
                    qs = [q for q in itm_jobs[vid] if (q, vid) not in done_pairs]
                    if not qs:
                        continue
                    vt = _load_vid_batch([vid])
                    vis_tokens, _ = model.encode_vision(vt, test=True)  # (1, N, 1408)
                    # Run 5-layer fusion in chunks of 32 queries
                    for s in range(0, len(qs), 32):
                        sq = qs[s: s + 32]
                        t_e = torch.stack([q_to_layer18[q][0] for q in sq], dim=0)
                        t_m = torch.stack([q_to_layer18[q][1] for q in sq], dim=0)
                        v_exp = vis_tokens.expand(len(sq), -1, -1)
                        v_att = torch.ones(v_exp.size()[:-1], dtype=torch.long, device=device)
                        fout = model.get_text_encoder()(
                            encoder_embeds=t_e,
                            attention_mask=t_m,
                            encoder_hidden_states=v_exp,
                            encoder_attention_mask=v_att,
                            return_dict=True,
                            mode="fusion",
                        )
                        logits = model.itm_head(fout.last_hidden_state[:, 0]).float()
                        log_odds = (logits[:, 1] - logits[:, 0]).cpu().tolist()
                        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                        for qstr, lo, pr in zip(sq, log_odds, probs):
                            f.write(json.dumps({"q": qstr, "v": vid, "itm_lo": float(lo), "itm_prob": float(pr)}, ensure_ascii=False) + "\n")


# =============================================================================
# Worker B: Router + GRPO Counterfactual Hypotheses for InternVideo2-1B Shortlists
# =============================================================================
def run_router_cf_worker(args) -> None:
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from cvr.anet_jev import (
        ACTIVE_FRAGILE_TYPES,
        CLAUSE_BINS,
        ClauseCFGRPOTrainer,
        ClauseJevFormatter,
        predict_clause_jev,
        resolve_predicted_clause_idx,
    )
    from cvr.counterfactual import FRAGILE_TYPES
    from cvr.factory import make_nli
    from cvr.router import JevFormatter, load_router, predict_router
    from cvr.utils import load_config, read_json, set_seed, write_json

    device = torch.device("cuda:0")
    out_dir = Path(args.worker_out_dir)
    cfg_anet = load_config("configs/activitynet.yaml", [])
    set_seed(42)

    if args.dataset_kind == "msrvtt":
        cfg_ms = load_config("outputs/stage2_clip4clip_qwen3vl8b/config.yaml", ["frames.n_frames=16"])
        shortlists = read_json(str(out_dir / "shortlists_iv2_16f.json"))
        jev_adapter = str(ROOT / "outputs/stage2_clip4clip_qwen3vl8b/router/best")
        tok_jev, model_jev = load_router(cfg_ms.router.base_model, adapter=jev_adapter, device="cuda:0", train=False)
        fmt_jev = JevFormatter(tok_jev, max_len=cfg_ms.router.max_len)

        rpreds = {}
        for sp in ("dev", "calib", "test"):
            rows_sp = shortlists[sp]
            lp = predict_router(model_jev, fmt_jev, rows_sp, device, batch_size=32, stat_temp=0.05, stat_k=10)
            with model_jev.disable_adapter():
                zp = predict_router(model_jev, fmt_jev, rows_sp, device, batch_size=32, stat_temp=0.05, stat_k=10)
            rpreds[sp] = {
                "lora_action": lp["action"].tolist(),
                "lora_fragile": lp["fragile"].tolist(),
                "zs_action": zp["action"].tolist(),
            }
            fb = lp["fragile"].argmax(axis=1)
            for idx, r in enumerate(rows_sp):
                fp = FRAGILE_TYPES[int(fb[idx])]
                r["pred_fragile"] = fp if fp != "none" else "action"
        write_json(str(out_dir / "shortlists_iv2_16f.json"), shortlists)
        write_json(str(out_dir / "router_preds_iv2_16f.json"), rpreds)
        del model_jev, tok_jev
        gc.collect()
        torch.cuda.empty_cache()

        hyps_cache = read_json(str(ROOT / "outputs/msrvtt_backbone_ablation_1k_16f/hyps_cache_msrvtt_16f.json"))
        if (out_dir / "hyps_iv2_msrvtt.json").is_file():
            cur = read_json(str(out_dir / "hyps_iv2_msrvtt.json"))
            hyps_cache["fragile"].update(cur.get("fragile", {}))
        missing = {}
        for sp in ("dev", "calib", "test"):
            for r in shortlists[sp]:
                fkey = f"{r['qid']}|{r['pred_fragile']}"
                if fkey not in hyps_cache["fragile"] and fkey not in missing:
                    missing[fkey] = {
                        "qid": r["qid"], "text": r["text"], "clauses": [r["text"]],
                        "target_clause_idx": 0, "fragile": r["pred_fragile"],
                    }
        if missing:
            best_grpo_dir = str(ROOT / "outputs/activitynet_1k_qwen3vl8b/choice1_jev_grpo/clause_grpo_3b/best")
            nli = make_nli(cfg_anet, device="cuda:0")
            trainer = ClauseCFGRPOTrainer(cfg_anet, verifier=None, nli=nli, out_dir=str(out_dir / "_tmp_grpo"))
            f_keys = list(missing.keys())
            f_rows = [missing[k] for k in f_keys]
            v3_raw = trainer.generate_spliced_greedy(f_rows, batch_size=32, disable_lora=True)
            set_peft_model_state_dict(trainer.model, load_file(os.path.join(best_grpo_dir, "adapter_model.safetensors")))
            v4_raw = trainer.generate_spliced_greedy(f_rows, batch_size=32, disable_lora=False)
            spec20 = importlib.util.spec_from_file_location("s20", ROOT / "scripts/20_msrvtt_16f_upgrade.py")
            s20 = importlib.util.module_from_spec(spec20)
            spec20.loader.exec_module(s20)
            for k, r, h3, h4 in zip(f_keys, f_rows, v3_raw, v4_raw):
                hyps_cache["fragile"][k] = {"v3": s20._match_punct(r["text"], h3), "v4": s20._match_punct(r["text"], h4)}
        write_json(str(out_dir / "hyps_iv2_msrvtt.json"), hyps_cache)

    else:
        shortlists = read_json(str(out_dir / "shortlists_iv2_anet_16f.json"))
        best_jev_dir = str(ROOT / "outputs/activitynet_1k_qwen3vl8b/choice1_jev_grpo/lora_jev_router/best")
        tok_jev, model_jev = load_router(cfg_anet.router.base_model, adapter=best_jev_dir, device="cuda:0", train=False)
        fmt_jev = ClauseJevFormatter(tok_jev, max_len=cfg_anet.router.max_len)
        rpreds = {}
        for sp in ("dev", "calib", "test"):
            rows_sp = shortlists[sp]
            lp = predict_clause_jev(model_jev, fmt_jev, rows_sp, device, 24, 0.05, 10)
            with model_jev.disable_adapter():
                zp = predict_clause_jev(model_jev, fmt_jev, rows_sp, device, 24, 0.05, 10)
            rpreds[sp] = {"lora_action": lp["action"].tolist(), "zs_action": zp["action"].tolist()}
            cb = lp["clause"].argmax(axis=1)
            fb = lp["fragile"].argmax(axis=1)
            for idx, r in enumerate(rows_sp):
                r["pred_clause_bin"] = CLAUSE_BINS[int(cb[idx])]
                r["pred_clause_idx"] = resolve_predicted_clause_idx(r, int(cb[idx]))
                r["pred_fragile"] = ACTIVE_FRAGILE_TYPES[int(fb[idx])]
                r["target_clause_idx"] = r["pred_clause_idx"]
                r["fragile"] = r["pred_fragile"]
        write_json(str(out_dir / "shortlists_iv2_anet_16f.json"), shortlists)
        write_json(str(out_dir / "router_preds_iv2_anet_16f.json"), rpreds)
        del model_jev, tok_jev
        gc.collect()
        torch.cuda.empty_cache()

        clause_hyps = read_json(str(ROOT / "outputs/activitynet_1k_qwen3vl8b/backbone_ablation_4917/clause_hyps_2b_8b.json"))
        if (out_dir / "hyps_iv2_anet.json").is_file():
            clause_hyps.update(read_json(str(out_dir / "hyps_iv2_anet.json")))
        missing = {}
        for sp in ("dev", "calib", "test"):
            for r in shortlists[sp]:
                key = f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"
                if key not in clause_hyps and key not in missing:
                    missing[key] = r
        if missing:
            print(f"[anet-iv2] Generating {len(missing)} uncached clause GRPO counterfactuals...", flush=True)
            best_grpo_dir = str(ROOT / "outputs/activitynet_1k_qwen3vl8b/choice1_jev_grpo/clause_grpo_3b/best")
            nli = make_nli(cfg_anet, device="cuda:0")
            trainer = ClauseCFGRPOTrainer(cfg_anet, verifier=None, nli=nli, out_dir=str(out_dir / "_tmp_grpo_anet"))
            m_keys = list(missing.keys())
            m_rows = [missing[k] for k in m_keys]
            v3_l = trainer.generate_spliced_greedy(m_rows, batch_size=24, disable_lora=True)
            set_peft_model_state_dict(trainer.model, load_file(os.path.join(best_grpo_dir, "adapter_model.safetensors")))
            v4_l = trainer.generate_spliced_greedy(m_rows, batch_size=24, disable_lora=False)
            for k, h3, h4 in zip(m_keys, v3_l, v4_l):
                clause_hyps[k] = {"v3": h3, "v4": h4}
        write_json(str(out_dir / "hyps_iv2_anet.json"), clause_hyps)


def _run_dual_sharded(mode: str, out_dir: Path) -> None:
    procs = []
    for s_id in (0, 1):
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--iv2_worker",
            "--worker_mode", mode,
            "--worker_out_dir", str(out_dir),
            "--worker_shard", str(s_id),
            "--worker_n_shards", "2",
        ]
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=_gpu_env(s_id))
        procs.append((s_id, p))
    for s_id, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"IV2 worker ({mode}) shard {s_id} failed with code {rc}")


def _prepare_msrvtt_iv2(out_dir: Path) -> dict:
    import numpy as np
    from cvr.utils import read_json, read_jsonl, write_json

    out_dir.mkdir(parents=True, exist_ok=True)
    q_train = read_jsonl(str(ROOT / "data/msrvtt/queries_train.jsonl"))
    v_all = read_jsonl(str(ROOT / "data/msrvtt/videos.jsonl"))
    v_train = [v["video_id"] for v in v_all if v["split"] == "train"]
    v_test = sorted({v["video_id"] for v in v_all if v["split"] == "test"})
    q_test = read_jsonl(str(ROOT / "data/msrvtt/queries_test.jsonl"))

    g8_q = [dict(q_train[idx], split="dev" if idx < 8500 else "calib") for idx in range(8000, 9000)]
    g8_v = v_train[8000:9000]
    all_vids = g8_v + v_test
    all_texts = [q["text"] for q in g8_q + q_test]

    merged_npz = out_dir / "iv2_msrvtt_16f_emb.npz"
    if not merged_npz.is_file():
        write_json(str(out_dir / "iv2_manifest.json"), {
            "frames_dir": str(ROOT / "data/msrvtt/frames"),
            "video_ids": all_vids,
            "texts": all_texts,
            "clauses": [],
            "max_txt_l": 64,
        })
        _run_dual_sharded("embed", out_dir)
        s0 = np.load(out_dir / "vid_emb_shard0.npy")
        s1 = np.load(out_dir / "vid_emb_shard1.npy")
        v_emb = np.zeros((len(all_vids), s0.shape[1]), dtype=np.float32)
        v_emb[0::2] = s0
        v_emb[1::2] = s1
        t_emb = np.load(out_dir / "text_emb.npy")
        np.savez(merged_npz, video=v_emb, text=t_emb)

    shortlists_path = out_dir / "shortlists_iv2_16f.json"
    if not shortlists_path.is_file():
        spec20 = importlib.util.spec_from_file_location("s20", ROOT / "scripts/20_msrvtt_16f_upgrade.py")
        s20 = importlib.util.module_from_spec(spec20)
        spec20.loader.exec_module(s20)
        d = np.load(merged_npz)
        sim_g8 = d["text"][:1000] @ d["video"][:1000].T
        sim_tst = d["text"][1000:] @ d["video"][1000:].T
        g8_rows, g8_m = s20._build_shortlist_from_sim(sim_g8, g8_q, g8_v, topk=16)
        for r, q in zip(g8_rows, g8_q):
            r["split"] = q["split"]
        tst_rows, tst_m = s20._build_shortlist_from_sim(sim_tst, q_test, v_test, topk=16)
        print(f"[InternVideo2-1B 16f | MSR-VTT 1K-A] Coarse R@1={tst_m['R@1']:.2f}%, R@5={tst_m['R@5']:.2f}%, R@10={tst_m['R@10']:.2f}%, R@16={tst_m['R@16_top_k_ceiling']:.2f}%", flush=True)
        shortlists = {
            "dev": [r for r in g8_rows if r["split"] == "dev"],
            "calib": [r for r in g8_rows if r["split"] == "calib"],
            "test": tst_rows,
            "coarse_metrics": {"g8": g8_m, "test": tst_m},
        }
        write_json(str(shortlists_path), shortlists)

    shortlists = read_json(str(shortlists_path))
    # Native Stage-2 ITM scoring on dev + test Top-16
    itm_jobs = defaultdict(list)
    for sp in ("dev", "test"):
        for r in shortlists[sp]:
            for v in r["cands"][:16]:
                if r["text"] not in itm_jobs[v]:
                    itm_jobs[v].append(r["text"])
    write_json(str(out_dir / "itm_jobs.json"), dict(itm_jobs))
    _run_dual_sharded("itm", out_dir)

    if not (out_dir / "hyps_iv2_msrvtt.json").is_file() or not (out_dir / "router_preds_iv2_16f.json").is_file():
        rc = subprocess.call(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--router_cf_worker", "--dataset_kind", "msrvtt", "--worker_out_dir", str(out_dir)],
            cwd=str(ROOT),
            env=_gpu_env(0),
        )
        if rc != 0:
            raise RuntimeError("MSR-VTT IV2 router_cf_worker failed")
    return read_json(str(shortlists_path))


def _prepare_anet_iv2(out_dir: Path) -> dict:
    import numpy as np
    from cvr.utils import load_config, read_json, read_jsonl, write_json

    out_dir.mkdir(parents=True, exist_ok=True)
    spec18 = importlib.util.spec_from_file_location("s18", ROOT / "scripts/18_backbone_ablation_anet.py")
    s18 = importlib.util.module_from_spec(spec18)
    sys.modules["s18"] = s18
    spec18.loader.exec_module(s18)

    cfg = load_config(str(ROOT / "configs/activitynet.yaml"), [])
    work = Path(cfg.paths.work_dir)
    data_dir = Path(cfg.paths.data_dir)
    source = read_jsonl(str(work / "router_data/router_data_3000.jsonl"))
    g2_q = [dict(r, video_id=r["gt"]) for r in source if r["split"] in ("dev", "calib")]
    g2_v = sorted({r["gt"] for r in g2_q})
    val_v = [v["video_id"] for v in read_jsonl(str(data_dir / "videos_val1_full.jsonl"))]
    val_q = read_jsonl(str(data_dir / "queries_val1_full.jsonl"))

    all_vids = g2_v + val_v
    all_q = g2_q + val_q
    all_paras = [q["text"] for q in all_q]
    flat_clauses = []
    cuts = [0]
    for q in all_q:
        cs = q.get("clauses") or [q["text"]]
        flat_clauses.extend(cs)
        cuts.append(len(flat_clauses))

    merged_npz = out_dir / "iv2_anet_16f_emb.npz"
    if not merged_npz.is_file():
        write_json(str(out_dir / "iv2_manifest.json"), {
            "frames_dir": str(cfg.paths.frames_dir),
            "video_ids": all_vids,
            "texts": all_paras,
            "clauses": flat_clauses,
            "max_txt_l": 160,
        })
        _run_dual_sharded("embed", out_dir)
        s0 = np.load(out_dir / "vid_emb_shard0.npy")
        s1 = np.load(out_dir / "vid_emb_shard1.npy")
        v_emb = np.zeros((len(all_vids), s0.shape[1]), dtype=np.float32)
        v_emb[0::2] = s0
        v_emb[1::2] = s1
        t_emb = np.load(out_dir / "text_emb.npy")
        c_emb = np.load(out_dir / "clause_emb.npy")
        np.savez(merged_npz, video=v_emb, para=t_emb, clauses=c_emb)

    shortlists_path = out_dir / "shortlists_iv2_anet_16f.json"
    if not shortlists_path.is_file():
        with np.load(merged_npz) as _zf:
            d = {k: _zf[k] for k in _zf.files}
        n_g2_v, n_g2_q = len(g2_v), len(g2_q)
        segs = [d["clauses"][a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        dev_idx = [i for i, q in enumerate(g2_q) if q["split"] == "dev"]
        _, dev_modes = s18.build_shortlist_rows(
            [g2_q[i] for i in dev_idx],
            d["para"][:n_g2_q][dev_idx],
            d["para"][:n_g2_q][dev_idx],
            [segs[i] for i in dev_idx],
            g2_v,
            d["video"][:n_g2_v],
            16,
            mode="para_default",
        )
        best_mode = max(dev_modes.keys(), key=lambda m: (dev_modes[m]["R@1"], dev_modes[m]["R@16_top_k_ceiling"]))
        g2_rows, _ = s18.build_shortlist_rows(
            g2_q, d["para"][:n_g2_q], d["para"][:n_g2_q], segs[:n_g2_q], g2_v, d["video"][:n_g2_v], 16, mode=best_mode
        )
        for r, q in zip(g2_rows, g2_q):
            r["split"] = q["split"]
            for k in ("label_action", "label_clause", "label_fragile"):
                r[k] = q[k]
        val_rows, val_modes = s18.build_shortlist_rows(
            val_q, d["para"][n_g2_q:], d["para"][n_g2_q:], segs[n_g2_q:], val_v, d["video"][n_g2_v:], 16, mode=best_mode
        )
        print(f"[InternVideo2-1B 16f | ActivityNet val_1 4917] Best mode={best_mode} -> {val_modes[best_mode]}", flush=True)
        shortlists = {
            "dev": [r for r in g2_rows if r["split"] == "dev"],
            "calib": [r for r in g2_rows if r["split"] == "calib"],
            "test": val_rows,
            "coarse_metrics": {"selected_on_dev": best_mode, "dev_modes": dev_modes, "val1_modes": val_modes},
        }
        write_json(str(shortlists_path), shortlists)

    shortlists = read_json(str(shortlists_path))
    itm_jobs = defaultdict(list)
    for sp in ("dev", "test"):
        for r in shortlists[sp]:
            for v in r["cands"][:16]:
                if r["text"] not in itm_jobs[v]:
                    itm_jobs[v].append(r["text"])
    write_json(str(out_dir / "itm_jobs.json"), dict(itm_jobs))
    _run_dual_sharded("itm", out_dir)

    if not (out_dir / "hyps_iv2_anet.json").is_file() or not (out_dir / "router_preds_iv2_anet_16f.json").is_file():
        rc = subprocess.call(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--router_cf_worker", "--dataset_kind", "activitynet", "--worker_out_dir", str(out_dir)],
            cwd=str(ROOT),
            env=_gpu_env(0),
        )
        if rc != 0:
            raise RuntimeError("ActivityNet IV2 router_cf_worker failed")
    return read_json(str(shortlists_path))


async def _score_all_missing_on_gpu(
    gpu_idx: int,
    port: int,
    frames_dir: str,
    is_long: bool,
    vlm_shard_path: Path,
    base_shard_path: Path,
    tokenizer,
    yes_jobs: list[tuple[str, str]],
    fc_jobs: list[tuple[str, tuple[str, ...], str]],
    qle_jobs: list[tuple[str, str]],
    tp_jobs: list[str],
    vp_jobs: list[str],
    lw_jobs: list[tuple[str, tuple[str, ...]]],
    s21_mod,
) -> None:
    from cvr.factory import make_verifier
    from cvr.utils import gather_progress, load_config
    from temp.run_activitynet_pilot import _wait_vlm_ready

    if not (yes_jobs or fc_jobs or qle_jobs or tp_jobs or vp_jobs or lw_jobs):
        return

    cfg_path = "configs/activitynet.yaml" if is_long else "outputs/stage2_clip4clip_qwen3vl8b/config.yaml"
    cfg_local = load_config(cfg_path, [
        "frames.n_frames=16",
        "frames.max_side=336",
        f"vlm.base_url=http://127.0.0.1:{port}/v1",
        f"vlm.model={VLM_MODEL_PATH}",
    ])
    log_path = vlm_shard_path.parent / f"vlm_iv2_gpu{gpu_idx}.log"
    proc, log_f = s21_mod._start_safe_vlm_server(VLM_MODEL_PATH, port, str(log_path), gpu_index=gpu_idx)
    try:
        await asyncio.to_thread(_wait_vlm_ready, proc, port, 300)
        verifier = make_verifier(cfg_local)
        verifier.concurrency = 20
        verifier.cache_size = 2200
        cli = s21_mod.AsyncRerankClient(f"http://127.0.0.1:{port}/v1", VLM_MODEL_PATH, frames_dir, tokenizer, concurrency=16)
        generic_q = s21_mod.GENERIC_CAPTION_LONG if is_long else s21_mod.GENERIC_CAPTION_SHORT

        async with verifier.client, cli.client:
            for start in range(0, len(yes_jobs), 1400):
                sub = yes_jobs[start: start + 1400]
                vals = await gather_progress([verifier.yes_log_odds(q, v) for q, v in sub], f"GPU{gpu_idx} IV2 yes/no {start+1}-{min(start+1400, len(yes_jobs))}/{len(yes_jobs)}")
                with vlm_shard_path.open("a", encoding="utf-8") as f:
                    for (q, v), val in zip(sub, vals):
                        f.write(json.dumps({"kind": "yes", "q": q, "v": v, "val": float(val)}, ensure_ascii=False) + "\n")

            for start in range(0, len(fc_jobs), 1000):
                sub = fc_jobs[start: start + 1000]
                vals = await gather_progress([verifier.forced_choice(q, list(h), v, n_perm=2, seed=42) for q, h, v in sub], f"GPU{gpu_idx} IV2 fc {start+1}-{min(start+1000, len(fc_jobs))}/{len(fc_jobs)}")
                with vlm_shard_path.open("a", encoding="utf-8") as f:
                    for (q, h, v), val in zip(sub, vals):
                        f.write(json.dumps({"kind": "fc", "q": q, "h": list(h), "v": v, "val": float(val)}, ensure_ascii=False) + "\n")

            if tp_jobs:
                vals = await gather_progress([cli.score_text_prior(q, is_long) for q in tp_jobs], f"GPU{gpu_idx} IV2 tprior ({len(tp_jobs)})")
                with base_shard_path.open("a", encoding="utf-8") as f:
                    for q, (m_lp, s_lp) in zip(tp_jobs, vals):
                        f.write(json.dumps({"kind": "tprior", "q": q, "mean": m_lp, "sum": s_lp}, ensure_ascii=False) + "\n")

            if vp_jobs:
                vals = await gather_progress([cli.score_qle(generic_q, v, is_long) for v in vp_jobs], f"GPU{gpu_idx} IV2 vprior ({len(vp_jobs)})")
                with base_shard_path.open("a", encoding="utf-8") as f:
                    for v, (m_lp, s_lp) in zip(vp_jobs, vals):
                        f.write(json.dumps({"kind": "vprior", "v": v, "mean": m_lp, "sum": s_lp}, ensure_ascii=False) + "\n")

            for start in range(0, len(qle_jobs), 1000):
                sub = qle_jobs[start: start + 1000]
                vals = await gather_progress([cli.score_qle(q, v, is_long) for q, v in sub], f"GPU{gpu_idx} IV2 QLE {start+1}-{min(start+1000, len(qle_jobs))}/{len(qle_jobs)}")
                with base_shard_path.open("a", encoding="utf-8") as f:
                    for (q, v), (m_lp, s_lp) in zip(sub, vals):
                        f.write(json.dumps({"kind": "qle", "q": q, "v": v, "mean": m_lp, "sum": s_lp}, ensure_ascii=False) + "\n")

            lw_sem = asyncio.Semaphore(3)

            async def _lw_one(q: str, ct: tuple[str, ...]) -> list[str]:
                async with lw_sem:
                    return await cli.sliding_window_listwise_16(q, list(ct))

            for start in range(0, len(lw_jobs), 100):
                sub = lw_jobs[start: start + 100]
                vals = await gather_progress([_lw_one(q, ct) for q, ct in sub], f"GPU{gpu_idx} IV2 Listwise {start+1}-{min(start+100, len(lw_jobs))}/{len(lw_jobs)}")
                with base_shard_path.open("a", encoding="utf-8") as f:
                    for (q, ct), ranked in zip(sub, vals):
                        f.write(json.dumps({"kind": "listwise", "q": q, "cands": list(ct), "ranked": ranked}, ensure_ascii=False) + "\n")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()


def _evaluate_iv2_dataset(
    dataset_label: str,
    is_long: bool,
    out_dir: Path,
    frames_dir: str,
    tokenizer,
    s16_mod,
    s20_mod,
    s21_mod,
) -> dict:
    import numpy as np
    from cvr.anet_jev import minmax_1d, rank_of_gt, score_deep_candidates
    from cvr.calibration import fit_temperature
    from cvr.metrics import retrieval_metrics, summarize_ranks
    from cvr.rerank import new_gt_rank, rerank_topk
    from cvr.router import ACTIONS
    from cvr.utils import load_config, read_json, read_jsonl, softmax_np

    shortlists_file = out_dir / ("shortlists_iv2_anet_16f.json" if is_long else "shortlists_iv2_16f.json")
    rpreds_file = out_dir / ("router_preds_iv2_anet_16f.json" if is_long else "router_preds_iv2_16f.json")
    hyps_file = out_dir / ("hyps_iv2_anet.json" if is_long else "hyps_iv2_msrvtt.json")

    shortlists = read_json(str(shortlists_file))
    rpreds = read_json(str(rpreds_file))
    hyps_data = read_json(str(hyps_file))

    # Load ITM scores
    itm_map = {}
    for s_id in (0, 1):
        p = out_dir / f"itm_scores_shard{s_id}.jsonl"
        if p.is_file():
            for row in read_jsonl(str(p)):
                itm_map[(row["q"], row["v"])] = (float(row["itm_lo"]), float(row["itm_prob"]))

    # Seed Yes/No + FC caches from all previous 16f runs!
    v0_jsonl = out_dir / "vlm_iv2_gpu0.jsonl"
    v1_jsonl = out_dir / "vlm_iv2_gpu1.jsonl"
    if is_long:
        spec18 = importlib.util.spec_from_file_location("s18_c", ROOT / "scripts/18_backbone_ablation_anet.py")
        s18_c = importlib.util.module_from_spec(spec18)
        spec18.loader.exec_module(s18_c)
        cfg_anet = load_config("configs/activitynet.yaml", [])
        seed_vc = s18_c.GlobalVLMCache(ROOT / "outputs/activitynet_1k_qwen3vl8b/backbone_ablation_4917/global_vlm_cache.jsonl")
        seed_vc.seed_from_existing_runs(cfg_anet)
        extra_vc = s20_mod.GlobalVLMCache16F([v0_jsonl, v1_jsonl])
        yes_cache = {**seed_vc.yes, **extra_vc.yes}
        fc_cache = {**seed_vc.fc, **extra_vc.fc}
        b_paths = [
            ROOT / "outputs/rerank_baselines_16f/anet_4917_16f_baselines_gpu0.jsonl",
            ROOT / "outputs/rerank_baselines_16f/anet_4917_16f_baselines_gpu1.jsonl",
            out_dir / "base_iv2_gpu0.jsonl",
            out_dir / "base_iv2_gpu1.jsonl",
        ]
    else:
        vc = s20_mod.GlobalVLMCache16F([
            ROOT / "outputs/msrvtt_backbone_ablation_1k_16f/vlm_cache_16f_gpu0.jsonl",
            ROOT / "outputs/msrvtt_backbone_ablation_1k_16f/vlm_cache_16f_gpu1.jsonl",
            v0_jsonl,
            v1_jsonl,
        ])
        yes_cache, fc_cache = vc.yes, vc.fc
        b_paths = [
            ROOT / "outputs/rerank_baselines_16f/msrvtt_16f_baselines_gpu0.jsonl",
            ROOT / "outputs/rerank_baselines_16f/msrvtt_16f_baselines_gpu1.jsonl",
            out_dir / "base_iv2_gpu0.jsonl",
            out_dir / "base_iv2_gpu1.jsonl",
        ]
    bcache = s21_mod.RerankBaselineCache(b_paths)

    yes_need, fc_need, qle_need, tp_need, vp_need, lw_need = set(), set(), set(), set(), set(), set()
    for sp in ("dev", "calib", "test"):
        for r in shortlists[sp]:
            q = r["text"]
            c16 = tuple(r["cands"][:16])
            h4 = (
                hyps_data[f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"]["v4"]
                if is_long
                else hyps_data["fragile"][f"{r['qid']}|{r['pred_fragile']}"]["v4"]
            )
            for v in c16:
                yes_need.add((q, v))
                if h4:
                    fc_need.add((q, tuple(h4), v))
            if sp in ("dev", "test"):
                tp_need.add(q)
                lw_need.add((q, c16))
                for v in c16:
                    qle_need.add((q, v))
                    vp_need.add(v)

    miss_yes = sorted([x for x in yes_need if x not in yes_cache], key=lambda x: (x[1], x[0]))
    miss_fc = sorted([x for x in fc_need if x not in fc_cache], key=lambda x: (x[2], x[0], x[1]))
    miss_qle = sorted([x for x in qle_need if x not in bcache.qle], key=lambda x: (x[1], x[0]))
    miss_tp = sorted([q for q in tp_need if q not in bcache.tprior])
    miss_vp = sorted([v for v in vp_need if v not in bcache.vprior])
    miss_lw = sorted([x for x in lw_need if x not in bcache.listwise], key=lambda x: (x[1][0], x[0]))

    print(
        f"[{dataset_label}] Cache hit summary -> Missing Yes/No: {len(miss_yes)}/{len(yes_need)}, "
        f"FC: {len(miss_fc)}/{len(fc_need)}, QLE: {len(miss_qle)}/{len(qle_need)}, "
        f"TPrior: {len(miss_tp)}/{len(tp_need)}, VPrior: {len(miss_vp)}/{len(vp_need)}, "
        f"Listwise: {len(miss_lw)}/{len(lw_need)}",
        flush=True,
    )

    if miss_yes or miss_fc or miss_qle or miss_tp or miss_vp or miss_lw:
        all_vids = sorted({v for _, v in miss_yes} | {v for _, _, v in miss_fc} | {v for _, v in miss_qle} | set(miss_vp))
        g0_vids = set(all_vids[: len(all_vids) // 2])

        async def _dual_score():
            await asyncio.gather(
                _score_all_missing_on_gpu(
                    0, 18040, frames_dir, is_long, v0_jsonl, out_dir / "base_iv2_gpu0.jsonl", tokenizer,
                    [x for x in miss_yes if x[1] in g0_vids],
                    [x for x in miss_fc if x[2] in g0_vids],
                    [x for x in miss_qle if x[1] in g0_vids],
                    miss_tp[0::2],
                    [v for v in miss_vp if v in g0_vids],
                    miss_lw[0::2],
                    s21_mod,
                ),
                _score_all_missing_on_gpu(
                    1, 18041, frames_dir, is_long, v1_jsonl, out_dir / "base_iv2_gpu1.jsonl", tokenizer,
                    [x for x in miss_yes if x[1] not in g0_vids],
                    [x for x in miss_fc if x[2] not in g0_vids],
                    [x for x in miss_qle if x[1] not in g0_vids],
                    miss_tp[1::2],
                    [v for v in miss_vp if v not in g0_vids],
                    miss_lw[1::2],
                    s21_mod,
                ),
            )

        asyncio.run(_dual_score())
        extra_vc = s20_mod.GlobalVLMCache16F([v0_jsonl, v1_jsonl])
        yes_cache.update(extra_vc.yes)
        fc_cache.update(extra_vc.fc)
        bcache = s21_mod.RerankBaselineCache(b_paths)

    # Populate scores & run zero-leakage dev tuning + calib routing/NP-CRC + test evaluation
    k_deep = 16
    for sp in ("dev", "calib", "test"):
        for r in shortlists[sp]:
            q = r["text"]
            h4 = (
                hyps_data[f"{r['qid']}|c{r['target_clause_idx']}|{r['fragile']}"]["v4"]
                if is_long
                else hyps_data["fragile"][f"{r['qid']}|{r['pred_fragile']}"]["v4"]
            )
            ylo = [yes_cache[(q, v)] for v in r["cands"][:k_deep]]
            yp = [float(1.0 / (1.0 + math.exp(-max(min(x, 60.0), -60.0)))) for x in ylo]
            r["yes_log_odds"] = ylo
            r["light_scores"] = yp
            r["h_v4"] = h4
            r["v4_fc_scores"] = [fc_cache[(q, tuple(h4), v)] if h4 else yp[j] for j, v in enumerate(r["cands"][:k_deep])]
            if sp in ("dev", "test"):
                r["itm_lo"] = [itm_map[(q, v)][0] for v in r["cands"][:k_deep]]
                r["itm_prob"] = [itm_map[(q, v)][1] for v in r["cands"][:k_deep]]

    dev_r, cal_r, tst_r = shortlists["dev"], shortlists["calib"], shortlists["test"]
    for r in dev_r + cal_r:
        rk_acc = int(r["gt_rank"])
        rk_lgt = rank_of_gt(r["gt"], s16_mod.score_light_candidates(r, 5, 0.7), rk_acc)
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

    def _logit_clip(probs, lo: float = -8.0, hi: float = 8.0) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        return np.clip(np.log(p / (1.0 - p)), lo, hi)

    wc_grid = [1.0, 2.0, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0]
    best_dir = max(
        ((float(np.mean([rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=b, use_light_evidence=False), r["gt_rank"]) == 1 for r in dev_r])), b)
         for b in [0.25, 0.35, 0.45, 0.55, 0.70, 0.80, 0.85, 0.95]),
        key=lambda x: x[0],
    )
    best_jnt = max(
        ((float(np.mean([rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=b, gamma_yes=g, use_light_evidence=True), r["gt_rank"]) == 1 for r in dev_r])), b, g)
         for b in [0.30, 0.40, 0.50, 0.65, 0.75, 0.85, 0.90] for g in [0.0, 0.20, 0.35, 0.50]),
        key=lambda x: x[0],
    )
    best_pm_d = max(
        ((float(np.mean([r["cands"][int(np.argmax(wc * np.asarray(r["scores"][:k_deep]) + wf * _logit_clip(r["v4_fc_scores"][:k_deep])))] == r["gt"] for r in dev_r])), wc, wf)
         for wc in wc_grid for wf in [0.15, 0.20, 0.35, 0.50, 0.70, 1.0]),
        key=lambda x: x[0],
    )
    best_pm_j = max(
        ((float(np.mean([r["cands"][int(np.argmax(wc * np.asarray(r["scores"][:k_deep]) + wf * _logit_clip(r["v4_fc_scores"][:k_deep]) + wy * np.clip(np.asarray(r["yes_log_odds"][:k_deep]), -8.0, 8.0)))] == r["gt"] for r in dev_r])), wc, wf, wy)
         for wc in wc_grid for wf in [0.15, 0.20, 0.35, 0.50, 0.70, 1.0] for wy in [0.10, 0.15, 0.25, 0.35, 0.45]),
        key=lambda x: x[0],
    )

    base_ranks = [int(r["gt_rank"]) for r in tst_r]
    ca_labels = np.asarray([ACTIONS.index(r["label_action"]) for r in cal_r], dtype=np.int64)
    cal_lg = np.asarray(rpreds["calib"]["lora_action"], dtype=np.float64)
    tst_lg = np.asarray(rpreds["test"]["lora_action"], dtype=np.float64)
    t_lora, _ = fit_temperature(cal_lg, ca_labels)
    s16_mod.BUDGET_GRID = [cpq * len(tst_r) for cpq in [3, 5, 8, 10, 12, 16, 20, 25, 32]]
    rout_lora = s16_mod.evaluate_router_suite(
        "lora_jev_calibrated", softmax_np(cal_lg / t_lora), softmax_np(tst_lg / t_lora),
        cal_r, [r["v4_fc_scores"] for r in cal_r], tst_r, [r["v4_fc_scores"] for r in tst_r], best_dir[1],
        alpha_list=(0.02, 0.03, 0.05),
    )

    def _pm_rk(r: dict, sc: np.ndarray) -> int:
        order = np.argsort(-sc, kind="stable")
        return rank_of_gt(r["gt"], [r["cands"][i] for i in order] + list(r["cands"][k_deep:]), r["gt_rank"])

    v4_cal = [rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=best_dir[1], use_light_evidence=False), r["gt_rank"]) for r in tst_r]
    v5_cal = [rank_of_gt(r["gt"], score_deep_candidates(r, r["v4_fc_scores"], k_deep, beta=best_jnt[1], gamma_yes=best_jnt[2], use_light_evidence=True), r["gt_rank"]) for r in tst_r]
    ours_summary_stub = {
        "dev_frozen_fusion": {
            "direct_beta": best_dir[1],
            "joint_beta": best_jnt[1],
            "joint_gamma_yes": best_jnt[2],
            "preserve_margin_direct_weights": {"w_coarse": best_pm_d[1], "w_fc": best_pm_d[2]},
            "preserve_margin_joint_weights": {"w_coarse": best_pm_j[1], "w_fc": best_pm_j[2], "w_yes": best_pm_j[3]},
        },
        "verification_ablation": {
            "V4_grpo_3b_plus_jev_fragile": {
                "calls_per_query": round(sum((2 if r["h_v4"] else 1) * 16 for r in tst_r) / len(tst_r), 2),
                "calibrated_log_odds": summarize_ranks(base_ranks, v4_cal),
            },
            "V5_calibrated_light_plus_grpo_cf": {
                "calls_per_query": round(16.0 + sum((2 if r["h_v4"] else 0) * 16 for r in tst_r) / len(tst_r), 2),
                "calibrated_log_odds": summarize_ranks(base_ranks, v5_cal),
            },
        },
        "routing_ablation": {"lora_jev_calibrated": rout_lora},
    }

    suite = s21_mod._evaluate_rerank_suite_for_tier(
        dataset_label, "internvideo2_1b_16f", dev_r, tst_r, bcache, True, ours_summary_stub, s16_mod
    )
    suite["Ours_Routed_and_NPCRC"]["full_router_suite"] = rout_lora
    suite["coarse_summary"] = shortlists.get("coarse_metrics", {})

    # Also evaluate official InternVideo2-Stage2 Native ITM reranker!
    itm_pure = [_pm_rk(r, np.asarray(r["itm_lo"][:k_deep])) for r in tst_r]
    best_itm_mm = max(
        ((float(np.mean([_pm_rk(r, b * minmax_1d(r["itm_lo"][:k_deep]) + (1.0 - b) * minmax_1d(r["scores"][:k_deep])) == 1 for r in dev_r])), b)
         for b in [0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95]),
        key=lambda x: x[0],
    )
    best_itm_pm = max(
        ((float(np.mean([_pm_rk(r, wc * np.asarray(r["scores"][:k_deep]) + wi * np.asarray(r["itm_lo"][:k_deep])) == 1 for r in dev_r])), wc, wi)
         for wc in wc_grid for wi in [0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5]),
        key=lambda x: x[0],
    )
    itm_mm = [_pm_rk(r, best_itm_mm[1] * minmax_1d(r["itm_lo"][:k_deep]) + (1.0 - best_itm_mm[1]) * minmax_1d(r["scores"][:k_deep])) for r in tst_r]
    itm_pm = [_pm_rk(r, best_itm_pm[1] * np.asarray(r["scores"][:k_deep]) + best_itm_pm[2] * np.asarray(r["itm_lo"][:k_deep])) for r in tst_r]
    suite["InternVideo2_Stage2_Native_ITM_ECCV2024"] = {
        "calls_per_query": 16.0,
        "pure_itm": summarize_ranks(base_ranks, itm_pure),
        "minmax_fused": summarize_ranks(base_ranks, itm_mm),
        "preserve_margin_fused": summarize_ranks(base_ranks, itm_pm),
    }
    w_ours = ours_summary_stub["dev_frozen_fusion"]["preserve_margin_joint_weights"]
    ours_v5_rk = [
        _pm_rk(
            r,
            w_ours["w_coarse"] * np.asarray(r["scores"][:k_deep])
            + w_ours["w_fc"] * _logit_clip(r["v4_fc_scores"][:k_deep])
            + w_ours["w_yes"] * np.clip(np.asarray(r["yes_log_odds"][:k_deep]), -8.0, 8.0),
        )
        for r in tst_r
    ]
    suite["paired_bootstrap_5000"]["Ours_V5_vs_Native_ITM_PM"] = s16_mod.paired_bootstrap_r1(
        np.asarray(ours_v5_rk) == 1, np.asarray(itm_pm) == 1
    )
    print(
        f"  Native IV2-ITM(PM/MM/Pu): R@1={suite['InternVideo2_Stage2_Native_ITM_ECCV2024']['preserve_margin_fused']['new']['R@1']:.2f}% / "
        f"{suite['InternVideo2_Stage2_Native_ITM_ECCV2024']['minmax_fused']['new']['R@1']:.2f}% "
        f"(Pure R@1={suite['InternVideo2_Stage2_Native_ITM_ECCV2024']['pure_itm']['new']['R@1']:.2f}%, "
        f"PureHFR={suite['InternVideo2_Stage2_Native_ITM_ECCV2024']['pure_itm']['flips']['HFR']:.2f}%)",
        flush=True,
    )
    return suite


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iv2_worker", action="store_true")
    ap.add_argument("--router_cf_worker", action="store_true")
    ap.add_argument("--worker_mode", choices=["embed", "itm"], default="embed")
    ap.add_argument("--dataset_kind", choices=["msrvtt", "activitynet"], default="msrvtt")
    ap.add_argument("--worker_out_dir", default="")
    ap.add_argument("--worker_shard", type=int, default=0)
    ap.add_argument("--worker_n_shards", type=int, default=2)
    args = ap.parse_args()

    if args.iv2_worker:
        run_iv2_embed_worker(args)
        return
    if args.router_cf_worker:
        run_router_cf_worker(args)
        return

    from transformers import AutoTokenizer
    from cvr.utils import read_json, set_seed, write_json

    set_seed(42)
    tok = AutoTokenizer.from_pretrained(VLM_MODEL_PATH, trust_remote_code=True)

    spec16 = importlib.util.spec_from_file_location("stage16", ROOT / "scripts/16_train_anet_jev_and_grpo.py")
    s16 = importlib.util.module_from_spec(spec16)
    sys.modules["stage16"] = s16
    spec16.loader.exec_module(s16)

    spec20 = importlib.util.spec_from_file_location("stage20", ROOT / "scripts/20_msrvtt_16f_upgrade.py")
    s20 = importlib.util.module_from_spec(spec20)
    spec20.loader.exec_module(s20)

    spec21 = importlib.util.spec_from_file_location("stage21", ROOT / "scripts/21_rerank_baselines_16f.py")
    s21 = importlib.util.module_from_spec(spec21)
    spec21.loader.exec_module(s21)

    base_out = ROOT / "outputs/internvideo2_1b_16f_benchmark"
    base_out.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results/msrvtt_16f_and_rerank_20261130"
    res_dir.mkdir(parents=True, exist_ok=True)

    ms_json_path = base_out / "msrvtt_internvideo2_1b_16f.json"
    if ms_json_path.is_file():
        print(f"=== [1/2] Loaded cached MSR-VTT 1K-A InternVideo2-1B result from {ms_json_path} ===", flush=True)
        ms_res = read_json(str(ms_json_path))
    else:
        print("=== [1/2] Preparing & Evaluating InternVideo2-1B (16f) on MSR-VTT 1K-A ===", flush=True)
        ms_out = base_out / "msrvtt"
        _prepare_msrvtt_iv2(ms_out)
        ms_res = _evaluate_iv2_dataset("msrvtt_1ka_iv2_16f", False, ms_out, str(ROOT / "data/msrvtt/frames"), tok, s16, s20, s21)
        write_json(str(ms_json_path), ms_res)

    print("\n=== [2/2] Preparing & Evaluating InternVideo2-1B (16f) on ActivityNet val_1 Full (4,917) ===", flush=True)
    an_out = base_out / "activitynet"
    _prepare_anet_iv2(an_out)
    an_res = _evaluate_iv2_dataset("activitynet_val1_4917_iv2_16f", True, an_out, str(ROOT / "data/activitynet_captions/cvr/frames"), tok, s16, s20, s21)
    write_json(str(base_out / "activitynet_internvideo2_1b_16f.json"), an_res)

    final_iv2 = {
        "msrvtt_1ka_internvideo2_1b_16f": ms_res,
        "activitynet_val1_4917_internvideo2_1b_16f": an_res,
    }
    write_json(str(base_out / "final_internvideo2_1b_16f_benchmark.json"), final_iv2)
    write_json(str(res_dir / "final_internvideo2_1b_16f_benchmark.json"), final_iv2)
    print(f"\n[stage22] COMPLETE! Saved -> {base_out / 'final_internvideo2_1b_16f_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
