"""Stage 22's preserve-margin V5 fusion for both verifier backends."""
import numpy as np

COARSE_GRID = (1, 2, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60)
FC_GRID = (.15, .20, .35, .50, .70, 1.)
YES_GRID = (.10, .15, .25, .35, .45)
WEIGHT_KEYS = ("w_coarse", "w_fc", "w_yes")


def signals_for(coarse, yes, fc):
    probability = np.clip(np.asarray(fc, dtype=np.float64), 1e-5, 1 - 1e-5)
    return np.asarray([
        coarse,
        np.clip(np.log(probability / (1 - probability)), -8, 8),
        np.clip(yes, -8, 8),
    ], dtype=np.float64)


def combine(signals, weights):
    wc, wf, wy = weights
    return wc * signals[..., 0, :] + wf * signals[..., 1, :] + wy * signals[..., 2, :]


def fit_on_dev(signals, targets):
    grid = ((wc, wf, wy) for wc in COARSE_GRID for wf in FC_GRID for wy in YES_GRID)
    return max(grid, key=lambda weights: np.count_nonzero(
        combine(signals, weights).argmax(axis=1) == targets))
