import asyncio
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from cvr.counterfactual import build_cf_messages, parse_hypotheses
from cvr.factory import make_nli, make_verifier
from cvr.utils import set_seed
from fanganC.common import atomic_json, read_json, read_jsonl, snapshot_config
from method2.full import Replay, SOURCE

out = Path(__file__).resolve().parent
old = Path('outputs/method2-full-20261122-220150')
_, cfg = snapshot_config(SOURCE)
cfg.vlm.base_url = 'http://127.0.0.1:18026/v1'
set_seed(42)


def generate():
    baseline = {x['qid']: x for x in read_json(old/'B_dev.json')['queries']}
    after = {x['qid']: x for x in read_json(old/'step_6482_dev.json')['queries']}
    pool = [r for r in read_jsonl(SOURCE/'snapshot/router_data.jsonl') if r['split'] == 'dev'
            and r['gt'] in r['cands'] and baseline[r['qid']]['upgrade'] and after[r['qid']]['upgrade']]
    rows = random.Random(42).sample(pool, 64)
    base = 'data/models/qwen2.5-3b-instruct'
    tok = AutoTokenizer.from_pretrained(base, padding_side='left')
    tok.pad_token = tok.pad_token or tok.eos_token
    model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).to('cuda'), old/'best').eval()
    nli = make_nli(cfg)
    for i, r in enumerate(rows):
        prompt = tok.apply_chat_template(build_cf_messages(r['text'], 'auto', 3), tokenize=False, add_generation_prompt=True)
        batch = tok(prompt, return_tensors='pt', add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            ids = model.generate(**batch, do_sample=True, temperature=1., top_p=1.,
                                 num_return_sequences=4, max_new_tokens=128, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(ids[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        r['variants'] = nli.filter_many([r['text']]*4, [parse_hypotheses(t, 3, r['text']) for t in texts])
        r['baseline_rank'] = baseline[r['qid']]['rank']
        if (i+1) % 8 == 0:
            print('generated', i+1, '/', len(rows), flush=True)
    atomic_json(out/'samples.json', rows)


async def score():
    verifier = make_verifier(cfg)
    verifier.cache_size = 64
    rows = read_json(out/'samples.json')
    for i, r in enumerate(rows):
        path = out/(r['qid'] + '.json')
        if path.exists():
            continue
        cands = r['cands']
        gt = cands.index(r['gt'])
        indices = [gt] + [j for j in range(len(cands)) if j != gt][:3]
        async def one(h):
            if not h:
                return dict(reward=-2., deep=await asyncio.gather(*(verifier.yes_prob(r['text'], c) for c in cands)))
            deep = await asyncio.gather(*(verifier.forced_choice(r['text'], h, c, n_perm=2, seed=42) for c in cands))
            proxy = await asyncio.gather(*(verifier.forced_choice(r['text'], h, cands[j], n_perm=1, seed=6482) for j in indices))
            return dict(reward=proxy[0]-max(proxy[1:]), deep=deep)
        records = await asyncio.gather(*(one(h) for h in r['variants']))
        atomic_json(path, records)
        if (i+1) % 8 == 0:
            print('verified', i+1, '/', len(rows), flush=True)


def summarize():
    rows = read_json(out/'samples.json')
    replay = Replay(rows, cfg)
    sets = [read_json(out/(r['qid']+'.json')) for r in rows]
    ranks = []
    for j in range(4):
        variant = [dict(r, deep_scores=v[j]['deep'], hyps=r['variants'][j]) for r,v in zip(rows, sets)]
        _, _, ranked, _ = replay.route('dev', variant, fixed=np.ones(len(rows), dtype=bool))
        ranks.append(ranked)
    ranks = np.stack(ranks, axis=1)
    rewards = np.array([[v['reward'] for v in vs] for vs in sets])
    chosen = ranks[np.arange(len(rows)), rewards.argmax(1)]
    before = np.array([r['baseline_rank'] for r in rows])
    atomic_json(out/'results.json', dict(n=len(rows), samples_per_query=4, split='dev',
        fixed_deep=True, baseline_hits=int((before == 1).sum()), reward_selected_hits=int((chosen == 1).sum()),
        mean_random_hits=float((ranks == 1).sum(axis=0).mean()), oracle_hits=int((ranks.min(1) == 1).sum()),
        fixes=int(((before != 1) & (chosen == 1)).sum()), harms=int(((before == 1) & (chosen != 1)).sum()),
        qids=[r['qid'] for r in rows], ranks=ranks.tolist(), rewards=rewards.tolist()))
    print('completed', out/'results.json', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'generate':
        generate()
    elif sys.argv[1] == 'score':
        asyncio.run(score())
    elif sys.argv[1] == 'summarize':
        summarize()
