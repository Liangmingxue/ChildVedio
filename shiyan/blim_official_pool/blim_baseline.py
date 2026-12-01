"""Stage 21 QLE + CPN adaptation without running the other baseline families."""
import numpy as np


def required_scores(rows, cache):
    pairs = {(row["text"], vid) for row in rows for vid in row["cands"]}
    missing_qle = pairs.difference(cache.qle)
    missing_prior = {vid for _, vid in pairs}.difference(cache.vprior)
    return sorted(missing_qle, key=lambda key: (key[1], key[0])), sorted(missing_prior), len(pairs)


def minmax(scores):
    low = scores.min(axis=1, keepdims=True)
    width = scores.max(axis=1, keepdims=True) - low
    return np.divide(scores - low, width, out=np.zeros_like(scores), where=width >= 1e-9)


def evaluate_blim(dev_rows, test_rows, cache):
    def inputs(rows):
        coarse = np.array([r["scores"] for r in rows])
        qle = np.array([[cache.qle[r["text"], v] for v in r["cands"]] for r in rows])
        prior = np.array([[cache.vprior[v] for v in r["cands"]] for r in rows])
        return coarse, qle, prior

    def values(data, params, method):
        coarse, qle, prior = data
        mode, alpha, coarse_weight, likelihood_weight = params
        corrected = qle[:, :, mode] - alpha * prior[:, :, mode]
        if method == "pure":
            return corrected
        if method == "mm":
            return coarse_weight * minmax(coarse) + likelihood_weight * minmax(corrected)
        return coarse_weight * coarse + likelihood_weight * corrected

    # The Stage 21 text prior is constant across candidates for one query.
    # Dropping that term leaves the ordering invariant, and avoids extra calls.
    dev, test = inputs(dev_rows), inputs(test_rows)
    target = np.array([r["cands"].index(r["gt"]) if r["gt"] in r["cands"] else -1 for r in dev_rows])
    best = {}
    grids = {
        "pure": ((mode, av, 0., 1.) for mode in range(2) for av in (0., .2, .4, .6, .8, 1.)),
        "mm": ((mode, av, 1-beta, beta) for mode in range(2)
               for beta in (.15, .25, .35, .50, .65, .75, .85) for av in (0., .25, .50, .75, 1.)),
        "pm": ((mode, av, wc, wq) for mode, grid in enumerate(
            ((.25, .50, 1., 1.5, 2.5, 4.), (.02, .05, .10, .20, .35, .50, 1.)))
               for wc in (.08, .12, .18, .25, .35, .50, .75, 1., 1.5, 5., 8., 12., 16., 20., 25., 30., 40.)
               for wq in grid for av in (0., .25, .50, .75, 1.)),
    }
    for method, grid in grids.items():
        def hits(params):
            return np.count_nonzero(values(dev, params, method).argmax(axis=1) == target)

        params = max(grid, key=hits)
        mode, alpha, wc, wq = params
        best[method] = {
            "weights": dict(use_sum=bool(mode), alpha_v=alpha, w_coarse=wc, w_qle=wq),
            "dev_r1": 100 * hits(params) / len(dev_rows),
            "scores": values(test, params, method),
        }
    return best
