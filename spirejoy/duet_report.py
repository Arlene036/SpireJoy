"""Matched Duet evaluation and replication of tower swaps on fresh openings."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from accord_flow import diagnostic
from cascade_report import EXTRA, supplement
from cascade_reward import KNOTS, transfers
from duet_fit import validated
from duet_probe import policies
from duet_reward import evidence
from duet_trial import DEV, POLICIES, ROOT, actors, validate_split
from match_report import cluster, high_turnover
from orbit_cross import CROSS, compare, outcomes
from pulse_report import draw_usage
from pulse_reward import REFERENCE, Pulse
from pulse_trace import account
from replica_probe import BLOCKS
from reprise_drivers import audit
from reprise_report import NEW, recurrences
from reprise_reward import KNOTS as NEW_KNOTS
from soft_fit import check
from switch_report import deltas
from tempo_report import AXES, evaluate
from v9_collect import ACTOR, ROLES, digest
from v9_score import raw
from vector_report import games


def interaction(rows, order=("duet", "duet_win", "orbit", "orbit_win")):
    """Subtract the old reward contrast from the new one. Pair all four by index."""
    x = np.array(
        [
            [[[r["win"], r["high"]] for r in rows[k][role]] for role in ROLES]
            for k in order
        ],
        dtype=float,
    ).sum(1)
    n = x.shape[1]
    idx = np.random.default_rng(96544).integers(n, size=(5000, n))

    def effect(totals):
        w, h = totals.T
        return np.array(
            [
                w / (n * len(ROLES)),
                h / (n * len(ROLES)),
                np.divide(h, w, out=np.full_like(h, np.nan), where=w > 0),
            ]
        ) @ [1, -1, -1, 1]

    value = effect(x.sum(1))
    boot = effect(x[:, idx].sum(2))
    out = {}
    for key, v, b in zip(("win", "high", "conditional"), value, boot, strict=True):
        good = b[np.isfinite(b)]
        if not len(good) or not np.isfinite(v):
            raise ValueError("undefined win fraction")
        out[key] = {
            "mean": float(v),
            "valid": len(good),
            "interval": np.quantile(good, [0.025, 0.975]).tolist(),
        }
    return out


def later(boss):
    """First visible disposition before another draw of the same instance."""
    d = Counter()
    pending = {}
    for _, (t, _, _, e) in boss["events"]:
        if e[0] == "draw":
            d["drawn"] += 1
            pending[e[1]] = t
        elif e[0] in ("play", "burn", "discard"):
            turn = pending.pop(e[1], None)
            if turn is None:
                continue
            if turn == t:
                d["same"] += 1
            elif turn < t:
                d["later_" + e[0]] += 1
            else:
                raise ValueError("unsorted log")
    if draw_usage(boss) != (d["same"], d["drawn"]):
        raise ValueError("incompatible draw counts")
    d["unused"] = d["drawn"] - d["same"]
    return d


def opportunity(boss):
    """Observation ceiling and a looser turn-level check, independent of reward."""
    ev = boss["events"]
    coverage = account(boss)
    graph = raw(boss, k=max(1, max(x[0] for _, x in ev)), detail=True)
    _, refresh = transfers(ev, graph)
    n = Counter(
        traced=coverage["traced"], untraced=coverage["total"] - coverage["traced"]
    )
    prior = set()
    turn = None
    direct = set()
    for i, (t, _, _, e) in ev:
        if turn != t:
            prior.clear()
            turn, closed = t, t == 0
        if e[0] == "enemy":
            closed = True
        if closed:
            continue
        if i in refresh:
            prior.add(refresh[i])
        if e[0] == "burn":
            prior.add("burn")
        if e[0] == "gain" and e[1] > 0:
            prior.add("gain")
        if e[0] == "hit":
            delta = max(0, e[2] - max(0, e[3]))
            n["scoped"] += delta
            if len(prior) >= 2:
                n["loose"] += delta
                if delta:
                    direct.add(t)
    n["opportunity_turns"] = len(direct)
    return n


def realized(role, path, rows, *, starts=DEV):
    ev, timing = Counter(), Counter()
    rule = Pulse(role)
    panel = []
    for g, row in zip(games(path, role, starts), rows, strict=True):
        w, h, joint = outcomes(g, rule)
        if (w, h) != (row["win"], row["high"]):
            raise ValueError("score drift")
        panel.append([w, h, joint])
        if not w:
            continue
        score, counts = evidence(g)
        ev.update(counts)
        ev.update(
            score_sum=score,
            games=int(bool(score)),
            repeated=int(counts["turns"] >= 2),
            high=int(h and bool(score)),
            joint=int(joint),
        )
        for b in g["bosses"].values():
            timing.update(later(b))
            ev.update(opportunity(b))
    if ev["traced"] + ev["untraced"] != ev["total"] or ev["linked"] > min(
        ev["traced"], ev["loose"]
    ):
        raise ValueError("inconsistent damage paths")
    return {"damage": ev, "timing": timing}, np.asarray(panel)


def replicate(out, cells):
    """Contrast the same four fixed policies on a disjoint panel."""
    src = Path("results/orbit-cross.json")
    ref = Path("results/orbit.json")
    old = json.loads(src.read_text())
    prev = json.loads(ref.read_text())
    if (
        old["collector"] != out["collector"]
        or prev["calibration"] != out["calibration"]
        or prev["panel"][1] >= DEV.start
        or old["main"] != digest(ref)
    ):
        raise ValueError("wrong parent panel")
    combined = {}
    for label in CROSS:
        arm = old["arms"][label]
        if arm["actors"] != out["actors"][label]:
            raise ValueError("changed parent")
        combined[label] = {}
        for role in ROLES:
            m = out["roles"][role]["policies"][label]
            v = dict(
                zip(
                    ("wins", "high", "joint"),
                    cells[role][label].sum(0).tolist(),
                    strict=True,
                ),
                starts=len(DEV),
            )
            if (
                v["high"] != m["proxy_high"]
                or v["joint"] != m["support"]["joint"]
                or v["wins"] != m["wins"]
            ):
                raise ValueError("wrong panel totals")
            combined[label][role] = Counter(arm["roles"][role]) + Counter(v)
    cells["pooled"] = {
        tag: np.mean([cells[k][tag] for k in ROLES], axis=0) for tag in CROSS
    }
    return {
        "source": digest(src),
        "combined": combined,
        "fresh": {k: compare(cell) for k, cell in cells.items()},
    }


def assemble(training, *, root, starts, labels, actor_fn, fileset, pairs, cross=()):
    """Check provenance and score the same metrics in each treatment arm."""
    common = next(iter(training.values()))["training"]
    screens = root / "screens.json"
    if json.loads(screens.read_text())["training"] != common:
        raise ValueError("different fork menus")
    probe = json.loads((root / "probe.json").read_text())
    if probe["actors"] != {k: digest(p) for k, p in fileset.items()} or probe[
        "inputs"
    ] != [digest(root / f"answers{i}.json") for i in range(len(BLOCKS))]:
        raise ValueError("different probe inputs")
    margins = json.loads((root / "margins.json").read_text())
    if margins["probe"] != digest(root / "probe.json"):
        raise ValueError("different margin probe")
    holdout = json.loads((root / "holdout.json").read_text())
    if holdout["probe"] != digest(root / "probe.json"):
        raise ValueError("different holdout probe")
    out = {
        "reprise": digest(NEW_KNOTS),
        "training": training,
        "screens": digest(screens),
        "holdout": holdout,
        "margins": margins,
        "panel": [starts.start, starts.stop - 1],
        "collector": digest(ACTOR),
        "calibration": digest(REFERENCE),
        "cascade": digest(KNOTS),
        "actors": {},
        "roles": {},
        "probe": probe,
        "pairs": {},
    }
    community = json.loads(Path("results/cover.json").read_text())
    rows = {k: {} for k in labels}
    cells = {k: {} for k in ROLES}
    for arm in labels:
        path = root / ("eval-" + arm)
        files = actor_fn(arm)
        check(path, files, starts, "eval")
        out["actors"][arm] = [digest(p) for p in files]
        for role in ROLES:
            stats = out["roles"].setdefault(
                role,
                {"community": community["roles"][role]["community"], "policies": {}},
            )
            rows[arm][role], meta = evaluate(role, path, starts=starts)
            supplement(role, path, rows[arm][role], meta, starts=starts)
            meta["support"] = diagnostic(games(path, role, starts), rows[arm][role])
            recurrences(path, role, rows[arm][role], meta, starts=starts)
            meta["linked"], panel = realized(role, path, rows[arm][role], starts=starts)
            if arm in cross:
                cells[role][arm] = panel
            stats["policies"][arm] = meta
    for a, b in pairs:
        out["pairs"][b + "_vs_" + a] = {
            "pooled": cluster(rows[a], rows[b]),
            "per_start": deltas(rows[a], rows[b], (*AXES, *EXTRA, *NEW)),
            **{role: high_turnover(rows[a][role], rows[b][role]) for role in ROLES},
        }
    return out, rows, cells


def report():
    validate_split()
    training = {k: validated(k) for k in ("duet_win", "duet")}
    if any(
        training["duet"][k] != training["duet_win"][k]
        for k in ("training", "paired", "head")
    ):
        raise ValueError("unpaired inputs")
    pairs = [
        ("orbit_win", "orbit"),
        ("orbit_win", "duet_win"),
        *((k, "duet") for k in POLICIES if k != "duet"),
    ]
    out, rows, cells = assemble(
        training,
        root=ROOT,
        starts=DEV,
        labels=POLICIES,
        actor_fn=actors,
        fileset=policies(),
        pairs=pairs,
        cross=CROSS,
    )
    out["interaction"] = interaction(rows)
    out["replication"] = replicate(out, cells)
    return out


if __name__ == "__main__":
    path = ROOT / "report.json"
    path.write_text(json.dumps(report(), indent=2, allow_nan=False) + "\n")
    drivers = audit(
        path,
        root=ROOT,
        starts=DEV,
        labels=POLICIES,
        actor_fn=actors,
        control="duet_win",
    )
    (ROOT / "drivers.json").write_text(
        json.dumps(drivers, indent=2, allow_nan=False) + "\n"
    )
