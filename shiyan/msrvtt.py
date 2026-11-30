"""MSR-VTT 1K-A routing replay with paired outcomes and matched action costs."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
stage = OUT / "stage2_clip4clip_qwen3vl8b"


def records(path):
    values = [json.loads(line) for line in path.read_text().splitlines()]
    index = {row["qid"]: row for row in values}
    assert len(index) == len(values) == 1000
    return index


def main():
    retrieval = records(stage / "retrieval/test.jsonl")
    routes = records(stage / "routes/test.jsonl")
    branches = [records(stage / "pipeline" / f"test_{name}.jsonl")
                for name in ("retriever", "light", "deep_prompt")]
    assert all(set(rows) == set(retrieval) for rows in [routes, *branches])
    ids = list(retrieval)
    ranks = np.array([[branch[q]["new_rank"] for branch in branches] for q in ids])
    base = ranks[:, 0]
    for branch in branches:
        assert np.array_equal(base, [branch[q]["base_rank"] for q in ids])
    actions = np.array([("accept", "light", "deep").index(routes[q]["action"]) for q in ids])
    margin = np.array([retrieval[q]["scores"][0] - retrieval[q]["scores"][1] for q in ids])
    # Deep uses a single yes/no per candidate if its hypothesis list is empty.
    cost = np.array([[0, len(branches[1][q]["scores"]),
                      len(branches[2][q]["scores"]) * (2 if branches[2][q]["hyps"] else 1)] for q in ids])
    strata = np.unique(cost, axis=0, return_inverse=True)[1]
    idx = np.arange(len(ids))
    margin_actions = actions.copy()
    random_hit = np.zeros(len(ids))
    for label in np.unique(strata):
        selected = idx[strata == label]
        order = selected[np.argsort(margin[selected], kind="stable")]
        margin_actions[order] = np.sort(actions[selected])[::-1]
        freq = np.bincount(actions[selected], minlength=3) / len(selected)
        random_hit[selected] = (ranks[selected] == 1) @ freq
    def summary(act):
        rank = ranks[idx, act]
        return dict(r1=100*np.mean(rank == 1), calls=int(cost[idx, act].sum()),
                    harmful=int(np.sum((base == 1) & (rank != 1))),
                    helpful=int(np.sum((base != 1) & (rank == 1))))
    jev, simple = summary(actions), summary(margin_actions)
    assert jev["calls"] == simple["calls"]
    diff = (ranks[idx, actions] == 1).astype(float) - (ranks[idx, margin_actions] == 1)
    rng = np.random.default_rng(42)
    interval = np.percentile([100*np.mean(rng.choice(diff, len(diff))) for _ in range(5000)], [2.5,97.5])
    generator = OUT / "method2-full-20261122-220150"
    fixed = {tag: json.loads((generator / f"{tag}_test.json").read_text())["report"]["fixed_original_routes"]
             for tag in ("B", "C")}
    result = dict(n=len(ids), protocol="cached prompt deep scorer, cost-stratified allocation replay",
                  learned=jev, margin=simple, random_expected_r1=100*random_hit.mean(),
                  learned_minus_margin_ci95=interval.tolist(), actions=np.bincount(actions,minlength=3).tolist(),
                  fixed_D3_routes_generator={"untrained_3B":fixed["B"], "GRPO_3B":fixed["C"]})
    (HERE / "msrvtt.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
