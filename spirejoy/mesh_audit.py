"""Read-only controls for JoyRM and post-training policy. Never feed any metric back."""

import argparse
import json
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

import cohort_audit
import horizon_choices
import tandem_alignment
import tandem_probe
from joyrm.mesh import MeshRewardModel, payment
from joyrm.wake import thin
from junction_data import write
from mesh_eval import actors
from mesh_rewards import ROOT
from pulse_reward import Pulse
from v9_collect import ROLES, digest
from wake_rewards import held
from weave_checks import context

VARIANTS = ("binary", "cohort", "mesh", "no_friction", "no_overlap", "unshielded")


def variants(r):
    if r["reward"] == 0:
        return dict.fromkeys(VARIANTS, 0.0)
    j, x, d = r["cohort_joy"], r["continuity"], r["friction"]
    return {
        "binary": 1.0,
        "cohort": r["cohort_reward"],
        "mesh": r["reward"],
        "no_friction": payment(j, x, 0)[1],
        "no_overlap": payment(j, j, d)[1],
        "unshielded": payment(j, x, r["raw_friction"])[1],
    }


def compare():
    judge = MeshRewardModel()
    pulses = {h: Pulse(h) for h in ROLES}
    rows = defaultdict(list)
    counts = defaultdict(Counter)
    for k, g in held():
        role = k[0].split("-")[0]
        p = pulses[role]
        r = judge.evaluate(g)
        high = g["won"] and p.target(thin(g)) >= p.reference["cut"]
        row = variants(r)
        row.update(win=g["won"], high=high)
        rows[k].append(row)
        if g["won"]:
            counts[role].update(
                wins=1,
                sheltered=bool(r["sheltered"]),
                friction=r["friction"],
                overlap=r["continuity"],
                hit=high,
                identity=bool(r["shared_pairs"]),
                none=not r["shared_pairs"] and high,
                dropped=bool(r["sheltered"]) and r["friction"] == 0,
            )
    same = {(*k, a): v[a::4] for k, v in rows.items() if len(v) == 12 for a in range(4)}
    if len(rows) != 160 or sum(map(len, rows.values())) != 784 or len(same) != 72:
        raise ValueError("different holdout")
    report = {"evidence": counts}
    for mode, group in (("options", rows), ("siblings", same)):
        report[mode] = {
            h: tandem_alignment.describe(
                {
                    k: v
                    for k, v in group.items()
                    if h == "overall" or k[0].startswith(h + "-")
                },
                VARIANTS,
                "mesh",
            )
            for h in (*ROLES, "overall")
        }
        print(mode, report[mode]["overall"]["agreement"], flush=True)
    write(ROOT / "held.json", report)


def permuted(channels, seed, n=64):
    """Shuffle within the second encounter's linked names. Keep its entire graph."""
    l, r = channels
    keys = sorted({k for x, y, _ in r["weights"] for k in (x, y)})
    if not l["weights"] or not keys:
        return 0.0
    w = {(x, y): v for x, y, v in l["weights"]}
    rng = np.random.default_rng(seed)

    def null():
        assigned = dict(zip(keys, rng.permutation(keys).tolist(), strict=True))
        return (
            sum(
                min(w.get(tuple(sorted([assigned[x], assigned[y]])), 0.0), v)
                for x, y, v in r["weights"]
            )
            ** 0.5
        )

    return mean(null() for _ in range(n))


def weights(k):
    if k == "rules":
        return actors("mesh")
    if k == "cohort":
        return actors("cohort")
    return cohort_audit.weights(k)


def menus():
    import torch

    from relay_context import sample
    from replica_probe import scores
    from v8_model import read_policy

    names = {
        "rules": "Mesh",
        "binary": "纯胜负",
        "instinct": "原版 Instinct",
        "cohort": "Cohort",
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
    for k in ("rules", "binary", "cohort"):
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
