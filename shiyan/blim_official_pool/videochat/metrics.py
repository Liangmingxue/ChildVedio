import numpy as np


def compare_r1(new, old):
    diff = new.astype(float) - old.astype(float)
    rng = np.random.default_rng(42)
    replicates = np.concatenate([
        diff[rng.integers(len(diff), size=(100, len(diff)))].mean(1) for _ in range(50)
    ])
    return dict(delta_pp=100 * float(diff.mean()),
                ci95_pp=(100 * np.percentile(replicates, [2.5, 97.5])).tolist())
