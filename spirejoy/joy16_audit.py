"""Read-only controls for JoyRM and post-training policy. Never feed any metric back."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

import cohort_audit
import horizon_choices
import mesh_observe
import tandem_alignment
import tandem_probe
from joy16_eval import actors
from joy16_replay import strip, traces
from joy16_rewards import AXES, ROOT, load
from joy16_rewards import variants as reward_vec
from joyrm.joy16 import Joy16RewardModel
from joyrm.wake import thin
from junction_data import write
from pulse_reward import Pulse
from v9_collect import ROLES, digest
from wake_rewards import held
from weave_checks import context

VARIANTS = ("binary", "joy16", *AXES)


def variants(r):
    return dict(zip(VARIANTS, [float(r["reward"] > 0), *reward_vec(r)], strict=True))


def transfer(rows):
    """Does the best mean training option still work on new streams of the same menu?
    Average over all tied options. Compare with uniform play on the very same streams.
    """
    from mesh_fit import comparisons

    training = {(row["key"], row["idx"]): y for row, y, _ in comparisons(load())}
    if training.keys() != rows.keys():
        raise ValueError("different menus")
    result = {}
    for h in (*ROLES, "overall"):
        m = [k for k in rows if h == "overall" or k[0].startswith(h + "-")]
        runs = []
        for k in m:
            outcomes = (
                np.array(
                    [[x["win"], x["joy16"], x["high"]] for x in rows[k]], dtype=float
                )
                .reshape(-1, 4, 3)
                .mean(0)
            )
            estimates = training[k].mean(0)
            opt = [np.ones(4, dtype=bool), *(col == col.max() for col in estimates.T)]
            runs.append([outcomes[pick].mean(0) for pick in opt])
        result[h] = {"n": len(m), "uniform_win_joy16": np.mean(runs, axis=0).tolist()}
    return result


def compare():
    judge = Joy16RewardModel()
    pulses = {h: Pulse(h) for h in ROLES}
    rows = defaultdict(list)
    counts = defaultdict(Counter)
    zone_games = ((key, g) for _, key, _, train, g in traces(False) if not train)
    for (k, old), (key, g) in zip(held(), zone_games, strict=True):
        if key != k[0] or mesh_observe.strip(strip(g)) != old:
            raise ValueError("held trajectories not aligned")
        role = k[0].split("-")[0]
        p = pulses[role]
        r = judge.evaluate(g)
        high = g["won"] and p.target(thin(old)) >= p.reference["cut"]
        row = variants(r)
        row.update(win=g["won"], high=high)
        rows[k].append(row)
        if g["won"]:
            counts[role].update(
                wins=1,
                reuse=r["rule16"]["reuse"],
                bonus=r["rule16"]["bonus"],
                hit=high,
            )
    same = {(*k, a): v[a::4] for k, v in rows.items() if len(v) == 12 for a in range(4)}
    if len(rows) != 160 or sum(map(len, rows.values())) != 784 or len(same) != 72:
        raise ValueError("different holdout")
    report = {"evidence": counts, "transfer": transfer(rows)}
    for mode, group in (("options", rows), ("siblings", same)):
        report[mode] = {
            h: tandem_alignment.describe(
                {
                    k: v
                    for k, v in group.items()
                    if h == "overall" or k[0].startswith(h + "-")
                },
                VARIANTS,
                "joy16",
            )
            for h in (*ROLES, "overall")
        }
        print(mode, report[mode]["overall"]["agreement"], flush=True)
    write(ROOT / "held.json", report)


def weights(k):
    if k == "rules":
        return actors("joy16")
    if k == "joy14":
        return actors(k)
    return cohort_audit.weights(k)


def menus():
    import torch

    from relay_context import sample
    from replica_probe import scores
    from v8_model import read_policy

    names = {
        "rules": "JoyRM 16",
        "binary": "纯胜负",
        "instinct": "原版 Instinct",
        "joy14": "JoyRM 14",
        "parent": "训练起点",
    }
    horizon_choices.generate(
        root=ROOT, policies=lambda: {k: weights(k)[-1] for k in names}, labels=names
    )
    rows, keys, _ = sample()
    if any(list(row["cls_kind"]) != [17, 17, 17, 18] for row in rows):
        raise ValueError("bad replay slot")
    diag = {}
    torch.set_num_threads(2)
    for k in ("rules", "binary", "joy14"):
        ctx = context(k, get_weights=weights)
        actor = weights(k)[-1]
        vs_skip = cohort_audit.against_skip(
            scores(read_policy(actor)[0].eval(), rows), keys
        )
        if digest(actor) != ctx["actor"] or any(
            not np.allclose(
                v["mean"], ctx["observed"][key]["margin_vs_skip"], atol=1e-5
            )
            for key, v in vs_skip.items()
        ):
            raise ValueError("policy drift")
        diag[k] = {"context": ctx, "vs_skip": vs_skip}
    write(ROOT / "context.json", diag)
    tandem_probe.main(ROOT, weights)
    choices = json.loads((ROOT / "choices.json").read_text())
    for k in diag:
        if choices["weights"][k] != diag[k]["context"]["actor"]:
            raise ValueError("unmatched choice policy")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["held", "menus"])
    if cli.parse_args().mode == "held":
        compare()
    else:
        menus()
