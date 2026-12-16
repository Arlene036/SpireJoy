"""Historical utility for the read-only V3 audit."""

from v2_signal import stats


def utility(d):
    s = stats(d)
    return s["win"] * (0.35 + 0.65 * s["proxy"] ** 3)
