"""Use simulated regret ranges only. Every option in the same menu gets the same scale."""

import numpy as np

from g56_policy import offset


def spread(scores):
    x = np.asarray(scores, dtype=np.int32)
    if x.ndim != 2 or len(x) != 3 or x.shape[1] < 2 or x.min() < -108 or x.max() > 0:
        raise ValueError("unsupported search probe")
    return np.float32(np.ptp(x, axis=0).sum()) / np.float32(108 * x.shape[1])


def adjusted(scores, gains):
    a, b = np.asarray(gains, dtype=np.float32) / np.float32(1e6)
    if not (0.15 <= float(a) <= 1.851 and 0.15 <= float(b) <= 1.851):
        raise ValueError("invalid gain")
    return offset(scores) * (a + spread(scores) * (b - a))
