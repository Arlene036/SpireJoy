"""Decision snapshots only. Do not credit an unobserved last hit."""

from collections import Counter
from itertools import groupby, pairwise


def measure(d):
    peak = chain = loop = burst = 0
    fast = burn = False
    highlights = []
    for fight, rows in groupby(d["trace"], lambda r: r[0]):
        rows = list(rows)
        if rows[0][1] != "boss" or rows[0][8] < 2:
            continue
        fast |= rows[-1][2] <= 3 and (
            d["outcome"] == "won" or fight < d["trace"][-1][0]
        )
        engine = False
        for turn, rs in groupby(rows, lambda r: r[2]):
            rs = list(rs)
            plays = [r[4] for r in rs if r[6] == "play" and r[4]]
            hits = rs[0][3] - rs[-1][3]
            repeated = max(
                Counter(
                    c
                    for c in plays
                    if c not in ("SHIV", "ANGER")
                    and not c.startswith(("DEFEND", "STRIKE"))
                ).values(),
                default=0,
            )
            peak = max(peak, hits)
            chain = max(chain, len(plays))
            if len(plays) >= 11:
                loop = max(loop, repeated)
            burst = max(burst, max((a[3] - b[3] for a, b in pairwise(rs)), default=0))
            engine |= bool(
                {c.removesuffix("_CARD") for c in plays}
                & {
                    "BURNING_PACT",
                    "CORRUPTION",
                    "FIEND_FIRE",
                    "SECOND_WIND",
                    "STOKE",
                    "THRASH",
                    "TRUE_GRIT",
                    "HAVOC",
                    "DRUM_OF_BATTLE",
                }
            )
            burn |= (
                d["char"] == "Ironclad"
                and engine
                and turn <= 4
                and rs[-1][5] >= 8
                and len(plays) >= 7
                and hits >= 45
            )
            highlights.append(
                {
                    "fight": fight,
                    "turn": turn,
                    "delta": hits,
                    "plays": plays,
                    "exhaust": rs[-1][5],
                }
            )
    tags = []
    if peak >= 210 or burst >= 125:
        tags.append("爆发")
    if fast:
        tags.append("速杀")
    if burn:
        tags.append("烧牌运转")
    if chain >= 14 or (loop >= 3 and chain >= 11):
        tags.append("长连打")
    return {
        "peak": peak,
        "burst": burst,
        "chain": chain,
        "loop": loop,
        "fast": fast,
        "burn": burn,
        "tags": tags,
        "fun": bool(tags) and d["outcome"] == "won",
        "best": max(
            highlights, key=lambda x: x["delta"] + 9 * len(x["plays"]), default=None
        ),
    }
