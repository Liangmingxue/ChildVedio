"""V5 verifier using BLiM's published VideoChat-Flash checkpoint and features."""
import argparse
from functools import lru_cache
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
POOL = HERE.parent
ROOT = POOL.parents[1]
ALIGNED = POOL / "run/aligned_std"
ASSETS = HERE / "assets"
RUN = HERE / "runtime"
sys.path[:0] = [str(ROOT), str(POOL), str(ASSETS / "BLiM")]

from cvr.anet_jev import rank_of_gt
from cvr.metrics import summarize_ranks
from cvr.vlm import FC_PROMPT, LETTERS, NONE_OPTION, VLMVerifier, YESNO_PROMPT
from pm_fusion import WEIGHT_KEYS, combine, fit_on_dev, signals_for


def read(path):
    return json.loads(path.read_text())


def annotations():
    manifest = read(ALIGNED / "shortlists_iv2_anet_16f.json")
    hypotheses = read(ALIGNED / "hyps_iv2_anet.json")
    rows = {}
    for split in ("dev", "test"):
        rows[split] = manifest[split]
        for row in rows[split]:
            key = f"{row['qid']}|c{row['target_clause_idx']}|{row['fragile']}"
            row["hypotheses"] = hypotheses[key]["v4"][:len(LETTERS)-2]
    assert len(rows["dev"]) == 500 and len(rows["test"]) == 4917
    assert {r["qid"] for r in rows["dev"]}.isdisjoint(r["qid"] for r in rows["test"])
    return rows


def request_signature(row):
    payload = [row["text"], row["cands"], row["hypotheses"], YESNO_PROMPT, FC_PROMPT]
    return sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


class VideoChatVerifier:
    def __init__(self, check_logits=False):
        import torch
        from transformers import AutoTokenizer
        from videochat_flash.modeling_videochat_flash import VideoChatFlashQwenForCausalLM
        from videochat_flash.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from videochat_flash.conversation import conv_templates
        from videochat_flash.mm_utils import tokenizer_image_token

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(ASSETS / "model"), local_files_only=True)
        model, loading_info = VideoChatFlashQwenForCausalLM.from_pretrained(
            str(ASSETS / "model"), torch_dtype=torch.float16,
            attn_implementation="sdpa", local_files_only=True, output_loading_info=True,
        )
        # The official checkpoint omits text-to-video generation layers.
        # V5 conditions on precomputed video features and uses the VTG path.
        generation_only = ("visual_head.", "model.visual_head.", "model.mm_projector.tvg_mlp.")
        missing = [name for name in loading_info["missing_keys"] if not name.startswith(generation_only)]
        if missing or loading_info["mismatched_keys"]:
            raise RuntimeError(f"Incomplete VideoChat load: {missing[:12]}, {loading_info['mismatched_keys'][:12]}")
        self.model = model.eval().to("cuda")
        self.check_logits = check_logits
        self.image_token = DEFAULT_IMAGE_TOKEN
        self.image_token_index = IMAGE_TOKEN_INDEX
        self.conversation = conv_templates["qwen_2"]
        self.tokenize = tokenizer_image_token

    @lru_cache(maxsize=256)
    def feature(self, video):
        return self.torch.load(ASSETS / "features" / f"{video}.pth",
                               weights_only=True, map_location="cpu").to("cuda", dtype=self.torch.float16)

    @lru_cache(maxsize=64)
    def token_ids(self, answers):
        ids = set()
        for answer in answers:
            for text in (answer, " " + answer):
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                if len(tokens) == 1 and self.tokenizer.decode(tokens).strip() == answer:
                    ids.add(tokens[0])
        if not ids:
            raise ValueError(f"No first-token IDs for {answers}")
        return sorted(ids)

    def first_token(self, videos, prompt, groups, batch_size):
        torch = self.torch
        conversation = self.conversation.copy()
        conversation.append_message(conversation.roles[0], f"{self.image_token}\n{prompt}")
        conversation.append_message(conversation.roles[1], None)
        ids = self.tokenize(conversation.get_prompt(), self.tokenizer,
                            self.image_token_index, return_tensors="pt").to("cuda")
        output = []
        with torch.inference_mode():
            for i in range(0, len(videos), batch_size):
                chunk = videos[i:i+batch_size]
                tokens = ids.unsqueeze(0).expand(len(chunk), -1)
                _, positions, mask, _, embeds, _ = self.model.prepare_inputs_labels_for_multimodal(
                    tokens, None, torch.ones_like(tokens), None, None,
                    [self.feature(v) for v in chunk], ["video"] * len(chunk),
                    image_sizes=[(448, 448)] * len(chunk), video_feature=True, tvg=False,
                )
                decoder, _ = self.model.get_model()(
                    inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                    use_cache=False, return_dict=True,
                )
                hidden = decoder.last_hidden_state
                assert hidden.shape[:2] == mask.shape
                last = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
                last = last.masked_fill(~mask.bool(), -1).amax(dim=1)
                row_ids = torch.arange(len(chunk), device=mask.device)
                logits = self.model.lm_head(hidden[row_ids, last]).float()
                if self.check_logits:
                    expected = self.model(inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                                          use_cache=False, return_dict=True).logits[row_ids, last].float()
                    answer_ids = sorted({i for g in groups for i in self.token_ids(g)})
                    torch.testing.assert_close(logits[:, answer_ids], expected[:, answer_ids], rtol=0, atol=0.125)
                values = [torch.logsumexp(logits[:, self.token_ids(g)], dim=1) for g in groups]
                output.extend(torch.stack(values, dim=1).cpu().tolist())
        return np.asarray(output)

    def score(self, row, batch_size):
        videos, q = row["cands"], row["text"]
        values = self.first_token(videos, YESNO_PROMPT.format(n=16, query=q),
                                  [("Yes", "yes", "YES"), ("No", "no", "NO")], batch_size)
        yes = values[:, 0] - values[:, 1]
        hypotheses = row["hypotheses"]
        if not hypotheses:
            return yes, 1 / (1 + np.exp(-np.clip(yes, -60, 60)))
        options = [q, *hypotheses, NONE_OPTION]
        letters = LETTERS[:len(options)]
        probabilities = []
        for order in VLMVerifier._orders(len(options), 2, f"42|{q}"):
            lines = "\n".join(f"{letter}. {options[j]}" for letter, j in zip(letters, order, strict=True))
            vals = self.first_token(videos, FC_PROMPT.format(n=16, options=lines),
                                    [(letter,) for letter in letters], batch_size)
            z = np.exp(vals - vals.max(axis=1, keepdims=True))
            probabilities.append(z[:, order.index(0)] / z.sum(axis=1))
        return yes, np.mean(probabilities, axis=0)


def load_scores(path):
    with path.open() as stream:
        return {r["qid"]: r for line in stream if (r := json.loads(line))}


def run_worker(args, rows):
    shard = RUN / f"scores_{args.shard}.jsonl"
    rows = rows["dev"][args.shard::2] + rows["test"][args.shard::2]
    if args.smoke:
        rows = rows[:1] + [next(r for r in reversed(rows) if r["hypotheses"])]
        shard = RUN / f"smoke_{args.shard}.jsonl"
    done = load_scores(shard) if shard.exists() else {}
    for row in rows:
        if row["qid"] in done and done[row["qid"]]["signature"] != request_signature(row):
            raise RuntimeError(f"Stale VideoChat cache entry for {row['qid']}")
    remaining = [r for r in rows if r["qid"] not in done]
    if not remaining:
        return
    verifier = VideoChatVerifier(check_logits=args.smoke)
    with shard.open("a", buffering=1) as stream:
        for i, row in enumerate(remaining, 1):
            yes, fc = verifier.score(row, args.batch_size)
            if not (np.isfinite(yes).all() and np.isfinite(fc).all()):
                raise ValueError(f"Non-finite verifier scores for {row['qid']}")
            print(json.dumps(dict(qid=row["qid"], signature=request_signature(row), yes=yes.tolist(), fc=fc.tolist())), file=stream)
            if i % 25 == 0 or i == len(remaining):
                print(f"Shard {args.shard}: {i}/{len(remaining)} completed", flush=True)


def aggregate(rows):
    from metrics import compare_r1

    scores = {}
    for shard in range(2):
        scores.update(load_scores(RUN / f"scores_{shard}.jsonl"))
    expected = {r["qid"] for split in rows.values() for r in split}
    assert set(scores) == expected
    reference = read(ALIGNED / "results.json")
    old_weights = tuple(reference["frozen_weights"][key] for key in WEIGHT_KEYS)

    def signals(split):
        vectors = []
        for row in split:
            values = scores[row["qid"]]
            assert values["signature"] == request_signature(row)
            assert len(values["yes"]) == len(values["fc"]) == len(row["cands"])
            vectors.append(signals_for(row["scores"], values["yes"], values["fc"]))
        return np.stack(vectors)

    dev = rows["dev"]
    target = np.asarray([r["cands"].index(r["gt"]) if r["gt"] in r["cands"] else -1 for r in dev])
    weights = fit_on_dev(signals(dev), target)
    test = rows["test"]
    evidence = signals(test)
    original = {r["qid"]: r["official_rank"] for r in reference["queries"]}
    old = np.array([original[r["qid"]] for r in test])
    base = [r["gt_rank"] for r in test]

    def evaluate(vector):
        order = np.argsort(-combine(evidence, vector), axis=1, kind="stable")
        ranks = [rank_of_gt(r["gt"], [r["cands"][i] for i in idx], r["gt_rank"])
                 for r, idx in zip(test, order, strict=True)]
        return dict(weights=dict(zip(WEIGHT_KEYS, vector, strict=True)),
                    metrics=summarize_ranks(base, ranks),
                    paired_vs_qwen=compare_r1(np.asarray(ranks) == 1, old == 1),
                    ranks=dict(zip((r["qid"] for r in test), ranks, strict=True)))

    output = dict(checkpoint="OpenGVLab/VideoChat-Flash-Qwen2-7B_res448",
                  features="BLiM authors' precomputed ActivityNet features",
                  development_queries=len(dev), test_queries=len(test),
                  videochat_dev_calibrated=evaluate(weights),
                  qwen_weights_transferred=evaluate(old_weights))
    part = RUN / "results.part"
    part.write_text(json.dumps(output, indent=2))
    part.replace(RUN / "results.json")
    print(output["videochat_dev_calibrated"]["metrics"]["new"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rows = annotations()
    if args.shard is None:
        aggregate(rows)
    else:
        run_worker(args, rows)


if __name__ == "__main__":
    main()
