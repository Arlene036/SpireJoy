"""Matched four-cell comparison with a fixed external rule and paired uncertainty."""

import json
from pathlib import Path
from statistics import mean

import numpy as np

import braid_report
import joy16_report as ref
import joy16_rewards as rm
import mesh_observe
from effect_rules import load_vocab
from joy16_replay import strip
from joy17_eval import ALL, BINARY, LABELS, PANELS, ROOT, actors, check
from joyrm.joy16 import Joy16RewardModel
from joyrm.wake import thin
from junction_data import write
from mesh_loop import inspect, summarize
from pulse_reward import Pulse
from rise_report import observe
from v9_collect import ROLES, digest, read

OUT = Path("results/joy17.json")


def source(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def render(data):
    template = Path("joy16_review.html").read_text()
    if template.count("__DATA__") != 1 or template.count('value="joy16"') != 1:
        raise ValueError("unexpected audit page")
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    select = '<select id="actor" aria-label="策略"><option value="joy17">Joy17</option><option value="win17">纯胜负 + 熵</option></select>'
    html = template.replace('<input id="actor" type="hidden" value="joy16">', select)
    html = (
        html.replace("SPIREJOY　/　JOYRM 16", "SPIREJOY 17　/　JOYRM 16")
        .replace("新策略 A", "同开局 A")
        .replace("新策略 B", "同开局 B")
        .replace("训练回报 R", "规则回报 R")
        .replace(
            "function show(){",
            Path("joy17_review.js").read_text() + "\nfunction show(){",
        )
        .replace(
            "$('reset').onclick=reset", "annotateReward(g,x)\n $('reset').onclick=reset"
        )
        .replace(
            "</style>",
            ".row small{display:block;font-size:.72rem;line-height:1.1} .row{grid-template-columns:7.5em minmax(20px,1fr) 4.2rem}</style>",
        )
    )
    (ROOT / "rewards.html").write_text(
        html.replace("__DATA__", body.replace("<", r"\u003c"))
    )


def measure(panel, role, label, judge, v, ref_cards):
    pulse = Pulse(role)
    rows = []
    views = []
    pools = []
    cards = {k: [0] * 4 for k in ref_cards}
    for s in PANELS[panel]:
        (g,) = read(check(panel, label) / f"{role}-{s}.gz")
        receipt = judge.evaluate(g)

        class Receipt:
            def evaluate(self, game, r=receipt):
                return r

        row = observe(thin(mesh_observe.strip(strip(g))), Receipt(), pulse, v)
        rows.append(row)
        views.append(ref.view(g, receipt, bool(row["high"]), v))
        if not g["won"]:
            continue
        for k, values in braid_report.acquisition(g, receipt, cards).items():
            cards[k] = [x + y for x, y in zip(cards[k], values, strict=True)]
        q = receipt["rule16"]
        row.update(
            F=receipt["friction"], **{k: q[k] for k in ("P", *rm.TERMS)}, **q["styles"]
        )
        pools.extend(inspect(b) for b in g["bosses"].values())
    wins = [r for r in rows if r["wins"]]
    high = sum(r["high"] for r in wins)
    return (
        {
            "starts": len(rows),
            "wins": len(wins),
            "high": high,
            "payment": mean(r["reward"] for r in rows),
            "mean_win": {
                k: mean(r[k] for r in wins)
                for k in ("size", "J", "P", "F", "closing_gain", *rm.TERMS, *rm.CASES)
            },
            "counts": {
                k: sum(r[k] for r in wins) for k in ("active", "draws", "self_high")
            },
            "joy_by_pulse": [
                [
                    sum(r["J"] for r in wins if r["high"] == x),
                    sum(r["high"] == x for r in wins),
                ]
                for x in (0, 1)
            ],
            "skips": [sum(r[k] for r in rows) for k in ("skips", "menus")],
            "picks": {
                k: [sum(r[c][k] for r in rows) for c in ("taken", "offered")]
                for k in cards
            },
            "held_played_both_core": cards,
            "circulation": summarize(pools),
        },
        views,
        [(r["wins"], r["high"], r["reward"]) for r in rows],
    )


def paired(rows, roles):
    rng = np.random.default_rng(1701)
    seen = set()
    draws = {k: np.zeros((5001, 3), dtype=float) for k in ALL}
    for panel, starts in PANELS.items():
        if seen.intersection(starts):
            raise ValueError("overlapping panels")
        seen.update(starts)
        n = len(starts)
        idx = rng.integers(0, n, (5000, n))
        for k in ALL:
            x = sum(np.asarray(rows[panel, k, h]) for h in roles)
            if x.shape != (n, 3):
                raise ValueError("unaligned policies")
            draws[k] += np.vstack((x.sum(0), x[idx].sum(1)))

    def score(x):
        w, z, r = x.T
        n = len(seen) * len(roles)
        return np.array([w / n, z / w, z / n, r / n]).T

    delta = {}
    for a, b in (
        ("joy17", "win17"),
        ("joy17", "joy16"),
        ("joy17", "binary"),
        ("win17", "binary"),
    ):
        x = score(draws[a]) - score(draws[b])
        fields = ["win", "share", "overall", "reward"]
        if b == "binary":
            # Missing event callers in the archived binary traces.
            x = x[:, :3]
            fields.pop()
        if not np.isfinite(x).all():
            raise ValueError("undefined metric")
        lo, hi = np.quantile(x[1:], [0.025, 0.975], axis=0)
        delta[a + "_" + b] = dict(
            zip(fields, np.array([x[0], lo, hi]).T.tolist(), strict=True)
        )
    return delta


def cached(panel, label, h, previous):
    if label == "binary":
        return [(w, z, np.nan) for w, z in ref.baseline(panel, h, label, previous)]
    pulse = Pulse(h)
    judge = Joy16RewardModel()
    rows = []
    for s in PANELS[panel]:
        (g,) = read(check(panel, label) / f"{h}-{s}.gz")
        high = (
            g["won"]
            and pulse.target(thin(mesh_observe.strip(strip(g))))
            >= pulse.reference["cut"]
        )
        rows.append((int(g["won"]), int(high), judge.evaluate(g)["reward"]))
    if not np.allclose(
        np.sum(rows, axis=0),
        [previous["wins"], previous["high"], previous["payment"] * len(rows)],
    ):
        raise ValueError("archive drift")
    return rows


def report():
    old = json.loads(ref.OUT.read_text())
    hashes = {k: list(map(digest, actors(k))) for k in ALL}
    data = {"examples": ref.examples()}
    out = {
        "judge": digest(rm.PACKAGE),
        "observer": digest(BINARY),
        "actors": hashes,
        "baseline": {
            h: {
                "community": old["baseline"][h]["community"],
                "instinct": old["baseline"][h]["instinct"]["picks"],
            }
            for h in ROLES
        },
        "updates": {},
        "sources": {
            str(p): digest(p)
            for p in [
                *sorted(Path(".").glob("joy17_*.py")),
                Path("joy16_review.html"),
                Path("joy17_review.js"),
                Path("joyrm/joy16.py"),
                Path("joy16_report.py"),
                Path("joyrm/lineage.py"),
                ref.OUT,
            ]
        },
    }
    if old["judge"] != out["judge"] or old["observer"] != out["observer"]:
        raise ValueError("different evaluator")
    for k in LABELS:
        d = source(k + "/summary")
        out["updates"][k] = {
            f: d[f] for f in ("delta", "path", "solve", "signal", "column")
        }
        out["entropy"] = d["config"]["entropy"]
    for tag in (
        "temperature",
        "probe",
        "context",
        "factor",
        "split",
        "credit",
        "cycle",
        "transfer",
        "choices",
    ):
        out["menus" if tag == "choices" else tag] = source(tag)
    for key in ("credit", "cycle"):
        if out[key]["judge"] != out["judge"]:
            raise ValueError("different scoring program")
    from joy17_cross import ARMS, EXTRA, exe, weights

    for arm, (_, _, schedule) in (ARMS | EXTRA).items():
        manifest = out["split" if arm in EXTRA else "factor"]["manifest"][arm]
        if manifest[0] != digest(exe(schedule)) or manifest[-3:] != list(
            map(digest, weights(arm))
        ):
            raise ValueError("different continuation policy")
    if out["factor"]["streams"] != out["split"]["streams"] or any(
        out["factor"]["summary"][role]["jj"] != out["split"]["summary"][role]["jj"]
        for role in ROLES
    ):
        raise ValueError("unmatched temperature controls")
    if out["probe"]["actors"]["rules"] != hashes["joy17"][-1]:
        raise ValueError("stale inventory probe")
    if hashes != out["temperature"]["actors"]:
        raise ValueError("wrong entropy panel")
    for k in ALL:
        if hashes[k][-1] != out["transfer"]["weights"][k]:
            raise ValueError("stale opening comparison")
        name = "rules" if k == "joy17" else k
        if (
            not hashes[k][-1]
            == out["menus"]["weights"][name]
            == out["context"][name]["actor"]
        ):
            raise ValueError("different menu weights")
        if k not in LABELS and hashes[k] != old["actors"][k]:
            raise ValueError("different reference actor")
    judge = Joy16RewardModel()
    v = load_vocab()
    rows = {}
    for panel in PANELS:
        out[panel] = {k: {} for k in ALL}
        data[panel] = []
        for h in ROLES:
            views = {}
            for k in ALL:
                if k in LABELS:
                    stats, views[k], rows[panel, k, h] = measure(
                        panel, h, k, judge, v, out["baseline"][h]["community"]
                    )
                else:
                    stats = old[panel]["stats"][k][h]
                    rows[panel, k, h] = cached(panel, k, h, stats)
                out[panel][k][h] = stats
                print(panel, k, h, stats["wins"], stats["high"], flush=True)
            for i, s in enumerate(PANELS[panel]):
                data[panel].append(
                    {
                        "hero": h,
                        "opening": s,
                        "results": {k: views[k][i] for k in LABELS},
                    }
                )
    out["paired"] = {h: paired(rows, [h]) for h in ROLES}
    out["paired"]["overall"] = paired(rows, ROLES)
    write(OUT, out)
    render(data)


if __name__ == "__main__":
    report()
