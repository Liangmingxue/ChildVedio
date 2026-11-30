"""Warm online reranking cost with a common precomputed 8B shortlist."""
import asyncio
import json
import time
from pathlib import Path
import numpy as np

from activitynet import HERE, adapters, cfg, prepare, r16, s, save, weights

async def run_arm(name, batch, T, router, fmt, trainer, verifier):
    start = time.perf_counter()
    logits = None
    def select(rows):
        pred = s.predict_clause_jev(router,fmt,rows,s.torch.device("cuda:0"),8,0.05,cfg.retriever.stat_k)
        for row,cb,fb in zip(rows,pred["clause"].argmax(1),pred["fragile"].argmax(1)):
            row["target_clause_idx"] = s.resolve_predicted_clause_idx(row,int(cb))
            row["fragile"] = s.ACTIVE_FRAGILE_TYPES[fb]
        return pred["action"]
    n = len(batch)
    if name in ("jev","v5"):
        logits = select(batch)
    if name == "jev":
        acts,_ = r16.allocate_three_stage_budget(s.softmax_np(logits/T),5*n)
    elif name == "margin":
        acts,_ = r16.allocate_three_stage_budget(r16.margin_pseudo_probs(batch,cal_refs),5*n)
    else:
        acts = np.full(n,2 if name=="v5" else 1)
    deep = [row for row,a in zip(batch,acts) if a==2]
    if deep and name=="margin":
        select(deep)
    hyps = dict(zip([r["qid"] for r in deep],trainer.generate_spliced_greedy(deep,batch_size=8))) if deep else {}
    slots = asyncio.Semaphore(4)
    async def evaluate(row,act):
        async with slots:
            fc = []
            k = 16 if name=="v5" else (5 if act==1 else 0)
            h = hyps.get(row["qid"],[])
            if act==2 and not h:
                k=16
            yes = await asyncio.gather(*(verifier.yes_log_odds(row["text"],v) for v in row["cands"][:k]))
            row["yes_log_odds"]=yes
            if act==2:
                fc = (await asyncio.gather(*(verifier.forced_choice(row["text"],h,v,n_perm=2,seed=cfg.seed)
                       for v in row["cands"]))) if h else 1/(1+np.exp(-np.clip(yes,-60,60)))
            if name=="v5":
                w=weights["preserve_margin_joint_weights"]
                p=np.clip(fc,1e-5,1-1e-5)
                score=w["w_coarse"]*np.array(row["scores"])+w["w_fc"]*np.clip(np.log(p/(1-p)),-8,8)+w["w_yes"]*np.clip(yes,-8,8)
                order=np.argsort(-score,kind="stable")
                rank=s.rank_of_gt(row["gt"],[row["cands"][i] for i in order], row["gt_rank"])
            else:
                rank=r16.compute_np_log_odds(row,int(act),fc,weights["direct_beta"])[0]
            return dict(qid=row["qid"],action=int(act),rank=int(rank),response_s=time.perf_counter()-start,
                        expected_calls=k+(32 if act==2 and h else 0))
    before=verifier.n_calls
    records=await asyncio.gather(*(evaluate(row,a) for row,a in zip(batch,acts)))
    wall=time.perf_counter()-start
    calls=verifier.n_calls-before
    assert sum(r["expected_calls"] for r in records)==calls
    return dict(n=n,r1=100*np.mean([r["rank"]==1 for r in records]),calls=calls,calls_per_query=calls/n,
                wall_s=wall,queries_per_s=n/wall,p95_response_s=np.percentile([r["response_s"] for r in records],95),
                action_counts=np.bincount(acts,minlength=3).tolist(),records=records)


async def main():
    global cal_refs
    data=s.read_json(str(HERE/"val_rows.json"))
    assert len(data)==4917
    audit=prepare(audit=True)
    T=audit["calibration"]["recomputed"]["temp"]
    cal_refs=s.read_json(str(HERE/"cost_calib_margins.json"))
    rng=np.random.default_rng(42)
    ids=rng.permutation(len(data))[:132]
    def clean(i):
        return {k:v for k,v in data[i].items() if k not in ("route_probs","target_clause_idx","fragile")}
    tok,router=s.load_router(cfg.router.base_model,adapter=str(adapters/"lora_jev_router/best"),device="cuda:0",train=False)
    fmt=s.ClauseJevFormatter(tok,max_len=cfg.router.max_len)
    trainer=s.ClauseCFGRPOTrainer(cfg,None,s.make_nli(cfg),str(HERE/"tmp"))
    s.set_peft_model_state_dict(trainer.model,s.load_file(str(adapters/"clause_grpo_3b/best/adapter_model.safetensors")))
    results={}
    for name in ("light","margin","jev","v5"):
        print("Starting",name,flush=True)
        proc,log=s._start_vlm_server(cfg.vlm.model,18026,str(HERE/f"cost_{name}.log"),1)
        try:
            s._wait_vlm_ready(proc,18026)
            verifier=s.make_verifier(cfg)
            async with verifier.client:
                await run_arm(name,[clean(i) for i in ids[:4]],T,router,fmt,trainer,verifier)
                results[name]=await run_arm(name,[clean(i) for i in ids[4:]],T,router,fmt,trainer,verifier)
            save("cost_measured.json",results)
        finally:
            proc.terminate()
            proc.wait()
            log.close()
    lines=["# ActivityNet 8B 在线核验成本","",
           "固定 128 条查询。模型预热后，同一批查询同时到达，最多四条并行核验。P95 包含批内排队、路由与生成。候选已生成；不计建库、粗排或一次性模型加载。各组独立启动核验服务，无历史答案缓存。","",
           "|策略|子集 R@1 (%)|请求/查询|查询/秒|P95 响应秒数|","|---|---:|---:|---:|---:|"]
    for name,r in results.items():
        lines.append(f"|{name}|{r['r1']:.2f}|{r['calls_per_query']:.2f}|{r['queries_per_s']:.3f}|{r['p95_response_s']:.2f}|")
    (HERE/"COST.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    s.set_seed(cfg.seed)
    asyncio.run(main())
