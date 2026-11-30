"""Identify historical image preprocessing by replaying cached verification calls."""
import asyncio
import json

from activitynet import HERE, ab, cfg, s, save


async def check():
    # Independently sample non-saturated yes/no scores for multiple videos.
    sample = []
    seen = set()
    with (ab / "global_vlm_cache.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["kind"] == "yes" and abs(r["val"]) < 4 and r["v"] not in seen:
                sample.append(r)
                seen.add(r["v"])
                if len(sample) == 16:
                    break
    results = []
    for frames, side in [(1,x) for x in (96,128,160,192,224,256,288,336,448)] + [(16,336)]:
        cfg.frames.n_frames = frames
        cfg.frames.max_side = side
        verifier = s.make_verifier(cfg)
        async with verifier.client:
            actual = await asyncio.gather(*(verifier.yes_log_odds(r["q"], r["v"]) for r in sample))
        errors = [abs(a-r["val"]) for a,r in zip(actual,sample)]
        results.append(dict(frames=frames,side=side,mean_abs_error=sum(errors)/len(errors),max_abs_error=max(errors)))
        save("input_replay.json",results)


if __name__ == "__main__":
    cfg.vlm.base_url = "http://127.0.0.1:18027/v1"
    p, log = s._start_vlm_server(cfg.vlm.model,18027,str(HERE/"probe.log"),1)
    try:
        s._wait_vlm_ready(p,18027)
        asyncio.run(check())
    finally:
        p.terminate()
        p.wait()
        log.close()
