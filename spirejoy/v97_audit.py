"""Post-update diagnostics for all chosen continuation rewards. Aggregate only."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch

from effect_rules import load_vocab
from v8_model import N, pack, read_policy
from v8_train import behavior, chunks
from v9_collect import ROLES, ROOT, weights
from v9_run import done
from v9_train import prepare, restore
from v97_run import BLOCK, CONTROL, MODEL, OUT, PREV, SOURCE


def stats(items):
    """Summarize chosen actions. A win alone does not imply positive advantage."""
    positive = [i for i in items if i["adv"] > 0]
    negative = [i for i in items if i["adv"] < 0]
    return {
        "negative": len(negative),
        "negative_above_source": sum(i["source_gain"] > 0 for i in negative),
        "negative_above_control": sum(i["delta"] > 0 for i in negative),
        "median_gap": float(np.median([i["gap"] for i in items])) if items else None,
        "median_source_gap": float(np.median([i["source_gap"] for i in items]))
        if items
        else None,
        "draws": len(items),
        "weight": sum(i["weight"] for i in items),
        "winning_draws": sum(i["won"] for i in items),
        "positive": len(positive),
        "positive_in_wins": sum(i["won"] for i in positive),
        "positive_with_higher_probability": sum(i["delta"] > 0 for i in positive),
        "positive_above_source": sum(i["source_gain"] > 0 for i in positive),
        "median_gain_vs_source": float(np.median([i["source_gain"] for i in items]))
        if items
        else None,
        "policy_term": sum(
            i["weight"] * i["adv"] * i.get("local", (1 - i["behavior_p"]) / 4)
            for i in items
        ),
        "median_log_p_gain": float(np.median([i["delta"] for i in items]))
        if items
        else None,
        "became_first_choice": sum(i["flip"] for i in items),
        "control_first_choice": sum(i["control_top"] for i in items),
        "trial_first_choice": sum(i["trial_top"] for i in items),
        "lost_first_choice": sum(
            i["control_top"] and not i["trial_top"] for i in items
        ),
    }


def inspect(
    batch,
    dense,
    nets,
    vocab,
    source,
    *,
    tail=False,
    fixed_bias=False,
    reward_spread=False,
):
    weights_ = np.array([0.2, 0.8])
    reference = np.array([r["adv"] @ weights_ for r in batch if r["n_classes"] > 1])
    center, scale = reference.mean(), max(1e-8, reference.std())
    by_name = defaultdict(list)
    for rows in chunks(dense):
        b = pack(rows)
        z0, z1 = [n.policy(b).double() for n in nets]
        old = behavior(rows, z0)
        if not torch.equal(torch.isfinite(old), torch.isfinite(z1)):
            raise ValueError("different policy support")
        delta = z1.log_softmax(-1) - z0.log_softmax(-1)
        source_z = source.policy(b).double()
        vs_source = z1.log_softmax(-1) - source_z.log_softmax(-1)
        if tail:
            from v913_sampling import local_derivative, tail_logits

            p = tail_logits(old).softmax(-1)
            if reward_spread:
                from v915_spread import local_slope

                local = local_slope(old, p)
            else:
                local = (1 - p) / 4 if fixed_bias else local_derivative(old)
        else:
            p = (old / 4).softmax(-1)
            local = (1 - p) / 4
        cold = old.softmax(-1)
        winners = torch.stack([z0.argmax(-1), z1.argmax(-1)], dim=1).tolist()
        for i, r in enumerate(rows):
            a = r["a"]
            previous, current = winners[i]
            name = (
                "SKIP"
                if r["cls_kind"][a] == 18
                else (
                    vocab[int(r["cat"][r["cls_tok"][a], N.C.XC["X_ID_MAIN"]])][
                        1
                    ].removesuffix("_CARD")
                    if r["cls_kind"][a] == 17
                    else "OTHER"
                )
            )
            item = {
                "weight": float(r["weight"]),
                "adv": float((r["adv"] @ weights_ - center) / scale)
                if r["n_classes"] > 1
                else 0.0,
                "won": int(r["target"][0]),
                "behavior_p": float(p[i, a]),
                "local": float(local[i, a]),
                "delta": float(delta[i, a]),
                "source_gain": float(vs_source[i, a]),
                "gap": float(z1[i].max() - z1[i, a]),
                "source_gap": float(source_z[i].max() - source_z[i, a]),
                "control_top": bool(previous == a),
                "trial_top": bool(current == a),
                "flip": int(previous != a and current == a),
                "rare": bool(cold[i, a] < 0.001),
            }
            by_name[name].append(item)
    items = [i for v in by_name.values() for i in v]
    result = {"all": stats(items), "rare": stats([i for i in items if i["rare"]])}
    return result, {k: stats(v) for k, v in sorted(by_name.items())}


@torch.no_grad()
def run(model=MODEL, control=CONTROL, dest=OUT, *, folder=OUT, block=BLOCK):
    if not (OUT / "replay.json").exists() or not all(done(p) for p in (model, control)):
        raise ValueError("missing comparison")
    tasks = [(r, s, folder / "train" / f"{r}-{s}.gz") for s in block for r in ROLES]
    checkpoint = json.loads((model / "summary.json").read_text())
    dense = defaultdict(list)
    groups, _, totals = prepare(
        tasks,
        restore(SOURCE)[0],
        json.loads((ROOT / "calibration.json").read_text()),
        block.start,
        build_lam=1.0,
        combat_lam=checkpoint.get("combat_lam", 0.95),
        all_rewards=dense,
        boss_pool=checkpoint.get("boss_pool", "peak"),
    )
    tail = checkpoint.get("tail", False)
    if tail != (
        json.loads((folder / "train/config.json").read_text())[0] == "tail4_all"
    ):
        raise ValueError("mismatched suffix law")
    first = block == BLOCK
    if "training_blocks" in checkpoint:
        expected = checkpoint["training_blocks"][folder.name]
    else:
        expected = (
            checkpoint.get("training_A", checkpoint["training"])
            if first
            else checkpoint["training"]
        )
    if totals != expected:
        raise ValueError("replay mismatch")
    if tail:
        exposure = json.loads((folder / "collected.json").read_text())["coverage"]
    else:
        exposure = json.loads((PREV / "exposure.json").read_text()) if first else None
    nets = [read_policy(weights(p)[0])[0].eval() for p in (control, model)]
    source = read_policy(weights(SOURCE)[0])[0].eval()
    vocab = load_vocab()
    report = {}
    records = []
    for role in ROLES:
        b = groups[role, False, False] + groups[role, False, True]
        report[role], cards = inspect(
            b,
            dense[role],
            nets,
            vocab,
            source,
            tail=tail,
            fixed_bias=checkpoint.get("fixed_bias", False),
            reward_spread=checkpoint.get("reward_spread", False),
        )
        if (
            report[role]["all"]["draws"] != len(dense[role])
            or (
                exposure is not None
                and (
                    report[role]["all"]["draws"] != exposure[role]["decisions"]
                    or report[role]["rare"]["draws"] != exposure[role]["rare_actions"]
                )
            )
            or not np.isclose(
                report[role]["all"]["weight"],
                sum(r["dtype"] == 10 and r["suffix"] for r in b),
            )
        ):
            raise ValueError("inconsistent exposure or mass")
        records.extend({"role": role, "choice": k, **d} for k, d in cards.items())
    with (dest / "coverage.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    (dest / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
