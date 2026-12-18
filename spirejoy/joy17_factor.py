"""Summarize the paired continuations separately from natural evaluation games."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations

import joy16_continue as ref
from joy17_cross import ARMS, EXTRA, ROOT, STREAMS, exe, weights
from joyrm.joy16 import Joy16RewardModel
from joyrm.wake import thin
from junction_data import write
from mesh_observe import strip
from pulse_reward import Pulse
from v9_collect import digest, read

CONTRASTS = {
    "build": (("ww", "jw"), ("wj", "jj")),
    "combat": (("ww", "wj"), ("jw", "jj")),
    "both": (("ww", "jj"),),
    "temperature": (("jj", "trial"),),
}


def paired(a, b):
    same = bool(a["picks"] and b["picks"] and a["picks"][0][:3] == b["picks"][0][:3])
    return Counter(
        pairs=1,
        both_win=a["won"] and b["won"],
        gained=not a["won"] and b["won"],
        lost=a["won"] and not b["won"],
        different_deck=sorted(a["deck"]) != sorted(b["deck"]),
        different_later_picks=[p[:4] for p in a["picks"]]
        != [p[:4] for p in b["picks"]],
        same_next_menu=same,
        different_next_choice=same and a["picks"][0][3] != b["picks"][0][3],
    )


def best(values, streams):
    v = [sum(values[(t, i)] for t in streams) for i in range(4)]
    return {i for i, s in enumerate(v) if s == max(v)}


def analyze(split=False):
    arms = {"jj": ARMS["jj"], **EXTRA} if split else ARMS
    contrasts = {k + "_only": (("jj", k),) for k in EXTRA} if split else CONTRASTS
    roots = ref.plan()
    prefix = ref.prefix("binary")
    manifest = {}
    for arm, (_, _, schedule) in arms.items():
        out = ROOT / ("cross-" + arm)
        files = [exe(schedule), *prefix, *weights(arm)]
        manifest[arm] = list(map(digest, files))
        if (
            json.loads((out / "config.json").read_text())
            != ["sweep", *manifest[arm], list(ref.OPENINGS)]
            or json.loads((out / "roots.json").read_text()) != roots
            or {p.stem for p in out.glob("*.gz")} != roots.keys()
        ):
            raise ValueError("unmatched sources")
    result = defaultdict(lambda: defaultdict(Counter))
    judge = Joy16RewardModel()
    for key, idx in roots.items():
        role = key.split("-")[0]
        pulse = Pulse(role)
        main = read(ref.ROOT / "suffix-binary" / (key + ".gz"))[0]
        act = next(p[0] for p in main["picks"] if p[-1] == idx)
        labels = [(t, i) for t in STREAMS for i in range(4)]
        paths = {}
        payoff = {}
        totals = result[role]
        for arm in arms:
            origin, *games = read(ROOT / ("cross-" + arm) / (key + ".gz"))
            if origin != main or [g["fork"] for g in games] != [
                [idx, act, t, i, 4] for t, i in labels
            ]:
                raise ValueError("bad pairing")
            if (
                arm in ("ww", "jj")
                and games[:4]
                != read(ref.ROOT / ("suffix-" + ARMS[arm][0]) / (key + ".gz"))[1:]
            ):
                raise ValueError("non-reproducible reference stream")
            paths[arm] = dict(zip(labels, games, strict=True))
            values = payoff[arm] = {}
            for slot, g in paths[arm].items():
                won = g["won"]
                high = (
                    won
                    and pulse.target(thin(strip(ref.strip(g))))
                    >= pulse.reference["cut"]
                )
                values[slot] = judge.evaluate(g)["reward"]
                totals[arm].update(
                    continuations=1, wins=won, high=high, reward=values[slot]
                )
            sets = [best(values, [t]) for t in STREAMS]
            totals[arm].update(
                menus=1,
                all_lost=max(values.values()) == 0,
                distinct_stream_pairs=sum(
                    not (a & b) for a, b in combinations(sets, 2)
                ),
            )
        for name, tests in contrasts.items():
            c = totals[name]
            for a, b in tests:
                c.update(
                    menus=1,
                    disjoint=not (best(payoff[a], STREAMS) & best(payoff[b], STREAMS)),
                    all_lost_either=not (
                        max(payoff[a].values()) and max(payoff[b].values())
                    ),
                )
                for slot in labels:
                    c.update(paired(paths[a][slot], paths[b][slot]))
    for role in list(result):
        for k, v in result[role].items():
            result["both_roles"][k].update(v)
    for table in () if split else result.values():
        for field in ("wins", "high", "reward"):
            ww, jw, wj, jj, trial = [
                table[k][field] for k in ("ww", "jw", "wj", "jj", "trial")
            ]
            n = table["ww"]["continuations"]
            table["effects_" + field].update(
                build=((jw - ww) + (jj - wj)) / (2 * n),
                combat=((wj - ww) + (jj - jw)) / (2 * n),
                interaction=(jj - wj - jw + ww) / n,
                temperature=(trial - jj) / n,
            )
    write(
        ROOT / ("split.json" if split else "factor.json"),
        {"summary": result, "manifest": manifest, "streams": list(STREAMS)},
    )
    print(dict(result["both_roles"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--split", action="store_true")
    analyze(cli.parse_args().split)
