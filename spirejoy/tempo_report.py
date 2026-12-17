"""Matched natural starts. Keep the old endpoint separate from the optimized score."""

import json
from collections import Counter
from pathlib import Path

from match_report import cluster, high_turnover
from pulse_reward import REFERENCE
from replica_probe import BLOCKS
from soft_fit import check
from switch_report import deltas, measure
from tempo_fit import validated
from tempo_probe import policies
from tempo_reward import KNOTS, Tempo, normalize, observe
from tempo_steps import LABEL, files_for, metadata
from tempo_trial import ARMS, FRESH_EVAL, POLICIES, ROOT, validate_split
from v5_report import CARDS
from v9_collect import ACTOR, ROLES, digest
from vector_report import games

AXES = (
    "J",
    "engine",
    "maximum",
    "tempo_return",
    "recurring",
    "both",
    "no_auto",
    "no_extra",
    "override",
)


def sensitivity(g, tag):
    """Suppress one evidence channel in the scorer. Leave the gameplay fixed."""
    if tag not in ("draw", "play"):
        raise ValueError("unknown channel")
    bosses = {}
    for key, b in g["bosses"].items():
        events = []
        for i, (turn, en, f, e) in b["events"]:
            if e[0] == tag:
                e = [*e[:3], tag == "draw", *e[4:]]
            events.append((i, (turn, en, f, e)))
        bosses[key] = dict(b, events=events)
    return observe(dict(g, bosses=bosses))[0]


def utilization(g, role):
    """Observe final holdings and actual fight events separately from draft choices."""
    out = {}
    if not g["won"]:
        return out
    for card in CARDS[role]:
        held = sum(c.removesuffix("_CARD") == card for c, _ in g["deck"])
        if not held:
            continue
        events = Counter()
        for b in g["bosses"].values():
            for _, (_, _, _, e) in b["events"]:
                if (
                    e[0] in ("play", "draw", "discard")
                    and e[2].removesuffix("_CARD") == card
                ):
                    events[e[0]] += 1
        out[card] = dict(
            events, held_wins=1, copies=held, played_wins=int(events["play"] > 0)
        )
    return out


def evaluate(role, path, starts=FRESH_EVAL):
    rows, meta = measure(role, path, starts)
    rule = Tempo(role)
    flags = Counter()
    usage = {c: Counter() for c in CARDS[role]}
    for g, r in zip(games(path, role, starts), rows, strict=True):
        raw, counts = observe(g)
        for card, record in utilization(g, role).items():
            usage[card].update(record)
        s = r["J"]
        e = normalize(raw, rule.q)
        top = max(s, e)
        no_auto = (
            normalize(sensitivity(g, "play"), rule.q) if counts.get("via_auto") else e
        )
        no_extra = (
            normalize(sensitivity(g, "draw"), rule.q) if counts.get("via_draw") else e
        )
        if not 0 <= max(no_auto, no_extra) <= e + 1e-8 or not 0 <= top <= r["win"]:
            raise ValueError("invalid score or non-monotone ablation")
        flags.update(counts)
        flags.update(
            override=int(e > s),
            auto_helps=int(no_auto < e),
            draw_helps=int(no_extra < e),
            auto_raises_max=int(max(no_auto, s) < top),
            draw_raises_max=int(max(no_extra, s) < top),
        )
        r.update(
            engine=e,
            maximum=top,
            tempo_return=0.2 * r["win"] + 0.8 * top,
            recurring=counts.get("recurring", 0),
            both=counts.get("both", 0),
            no_auto=no_auto,
            no_extra=no_extra,
            override=int(e > s),
        )
    meta["refresh"] = dict(flags)
    meta["utilization"] = usage
    for k in AXES:
        total = sum(r[k] for r in rows)
        meta["per_start"][k] = total / len(rows)
        if meta["wins"]:
            meta["win_means"][k] = total / meta["wins"]
    return rows, meta


def report():
    validate_split()
    training = {k: validated(k) for k in ARMS}
    training[LABEL] = metadata()
    if any(x["training"] != training["win"]["training"] for x in training.values()):
        raise ValueError("inconsistent inputs")
    # Keep run-local random state in the local manifests only.
    for model in training.values():
        del model["config"]["seed"]
    probe = json.loads((ROOT / "probe.json").read_text())
    if probe["actors"] != {k: digest(p) for k, p in policies().items()} or probe[
        "inputs"
    ] != [digest(ROOT / f"answers{i}.json") for i in range(len(BLOCKS))]:
        raise ValueError("stale probe")
    if probe["matched_step_actor"] != digest(files_for(LABEL)[-1]):
        raise ValueError("stale matched control")
    evidence = json.loads((ROOT / "evidence.json").read_text())
    if evidence["replay"] != training["win"]["training"]["sample_sha256"]:
        raise ValueError("stale audit")
    out = {
        "training": training,
        "panel": [FRESH_EVAL.start, FRESH_EVAL.stop - 1],
        "collector": digest(ACTOR),
        "calibration": digest(REFERENCE),
        "tempo": digest(KNOTS),
        "actors": {},
        "roles": {},
        "probe": probe,
        "evidence": evidence,
        "pairs": {},
    }
    comm = json.loads(Path("results/cover.json").read_text())
    labels = (*POLICIES, LABEL)
    rows = {k: {} for k in labels}
    for arm in labels:
        path = ROOT / ("eval-" + arm)
        files = files_for(arm)
        check(path, files, FRESH_EVAL, "eval")
        out["actors"][arm] = [digest(p) for p in files]
        for role in ROLES:
            stats = out["roles"].setdefault(
                role, {"community": comm["roles"][role]["community"], "policies": {}}
            )
            rows[arm][role], stats["policies"][arm] = evaluate(role, path)
    for a, b in [(k, "tempo") for k in labels if k != "tempo"] + [
        ("win", "pulse"),
        (LABEL, "pulse"),
        (LABEL, "win"),
        ("start", "win"),
    ]:
        out["pairs"][f"{b}_vs_{a}"] = {
            "pooled": cluster(rows[a], rows[b]),
            "per_start": deltas(rows[a], rows[b], AXES),
            **{role: high_turnover(rows[a][role], rows[b][role]) for role in ROLES},
        }
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
