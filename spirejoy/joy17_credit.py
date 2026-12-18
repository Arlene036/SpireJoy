"""Measure style coverage and reward actually lost on deleting just one score term."""

from collections import Counter, defaultdict
from math import isclose, sqrt
from statistics import mean

from joy16_replay import traces
from joy16_rewards import CASES, PACKAGE, load
from joy17_cross import ROOT
from joyrm.joy16 import Joy16RewardModel
from junction_data import write
from mesh_loop import inspect
from v9_collect import digest


def payment(general, styles):
    return 0.10 + 0.90 * min(1.0, general + 0.15 * max(styles.values())) ** 2


def removal(q, name, alternative=0.0):
    styles = q["styles"]
    if not 0 <= alternative <= styles[name] + 1e-10:
        raise ValueError("invalid knockout")
    if not isclose(payment(q["general"], styles), q["reward"], abs_tol=1e-12):
        raise ValueError("inconsistent receipt")
    delta = q["reward"] - payment(q["general"], dict(styles, **{name: alternative}))
    return max(0.0, delta)


def audit():
    table = load()
    judge = Joy16RewardModel()
    result = defaultdict(lambda: defaultdict(Counter))
    for split, key, i, train, g in traces():
        if not train:
            raise ValueError("invalid trajectory")
        h = key.split("-")[0]
        r = judge.evaluate(g)
        if not isclose(r["reward"], table[split][key][i], abs_tol=1e-9):
            raise ValueError("different payment")
        out = result[h]
        out["totals"].update(runs=1, wins=g["won"])
        if not g["won"]:
            continue
        q = r["rule16"]
        out["totals"].update(paid=q["reward"], bonus=q["bonus"], general=q["general"])
        for name in CASES:
            diff = removal(q, name)
            out[name].update(
                positive=q["styles"][name] > 0, marginal=diff > 1e-10, total=diff
            )
        if h != "Ironclad":
            continue
        direct = []
        compressed = False
        for b, f in zip(g["bosses"].values(), r["mechanisms"], strict=True):
            info = inspect(b)
            flow = f["flow"]
            strength = sqrt(
                f["active"]
                / info["opening"]
                * flow["support"].get("exhaust", 0)
                / flow["budget"]
            )
            cycle = f["compression_score"]
            if not isclose(
                max(strength, cycle), f["styles"]["exhaust_cycle"], abs_tol=1e-10
            ):
                raise ValueError("wrong path")
            direct.append(strength)
            compressed |= cycle > 0
            heavy = info["burn"] >= 11
            out["boss"].update(
                battles=1,
                eleven_plus=heavy,
                still_twenty=heavy and info["last"]["pool"] >= 20,
                positive=cycle > 0,
                positive_large=cycle > 0 and info["lowest"] > 8,
                positive_small=cycle > 0 and bool(info["cycle"]),
                strict_cycle=bool(info["cycle"]),
            )
        delta = removal(q, "exhaust_cycle", mean(direct))
        out["compression"].update(
            positive=compressed, marginal=delta > 1e-10, total=delta
        )
    if sum(t["totals"]["runs"] for t in result.values()) != 2464:
        raise ValueError("incomplete training split")
    write(ROOT / "credit.json", {"summary": result, "judge": digest(PACKAGE)})
    for h, data in result.items():
        print(h, dict(data))


if __name__ == "__main__":
    audit()
