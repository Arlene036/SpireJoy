"""Compare matched joint PPO and a paired, bounded build-head intervention."""

import json
from collections import Counter

import numpy as np

from match_audit import crosscheck, probe
from match_flow import flow
from match_trial import RANK, ROOT, SCHEDULE, check, validate_arm
from pulse_fit import ARMS, EVAL
from pulse_fit import ROOT as RANDOM
from pulse_report import AXES, assess, conditional, paired, report
from pulse_schedule import ROOT as COVER
from v9_collect import PARENT, ROLES, digest, weights
from vector_report import matched
from video_rules_audit import check_manifest


def change_by_act(role, rows, nets):
    """Reuse fixed menu evaluations to isolate the post-PPO readout's effect."""
    out = {}
    for row in rows:
        counts = out.setdefault(str(row["act"]), Counter())
        counts["offers"] += 1
        before, after = row["binary"], row["rules"]
        if before == after:
            continue
        if row["opts"][before][0] == 18:
            counts["from_skip"] += 1
        elif row["opts"][after][0] == 18:
            counts["to_skip"] += 1
        else:
            counts["other_changes"] += 1
    return out


def head_effect():
    # matched() uses the labels binary and rules for its two comparison slots.
    by_role = matched(
        policies={"parent": PARENT, "binary": ROOT / "pulse", "rules": RANK / "pulse"},
        observe=change_by_act,
    )
    return {
        k: {
            "menus": v["menus"],
            "by_act": v["strata"],
            **v["rules_vs_binary"],
        }
        for k, v in by_role.items()
    }


def high_turnover(control, variant):
    """Separate wins changing hands from score changes on shared wins."""
    counts = Counter()
    common = []
    for a, b in zip(control, variant, strict=True):
        if a["win"] and b["win"]:
            common.append([a["J"], b["J"]])
        for row in (a, b):
            if row["high"] and not row["win"]:
                raise ValueError("high score on a loss")
        if a["high"] and not b["high"]:
            counts["lost_score" if b["win"] else "lost_game"] += 1
        if b["high"] and not a["high"]:
            counts["gained_score" if a["win"] else "gained_game"] += 1
        counts["retained"] += int(a["high"] and b["high"])
    return {
        "high_changes": dict(counts),
        "common_quartiles": np.quantile(common, [0.25, 0.50, 0.75], axis=0).tolist()
        if common
        else None,
    }


def cluster(rows_a, rows_b):
    """Keep both characters and all policies at a game index together."""
    a, b = (
        np.array(
            [[[x["win"], x["high"]] for x in rows[k]] for k in ROLES], dtype=np.float64
        ).sum(0)
        for rows in (rows_a, rows_b)
    )
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("unpaired panel")
    ix = np.random.default_rng(96544).integers(len(a), size=(5000, len(a)))
    aa, bb = (mat[ix].sum(1) for mat in (a, b))
    ok = (aa[:, 0] > 0) & (bb[:, 0] > 0)
    if not ok.any():
        raise ValueError("undefined fraction")
    out = {}
    for i, key in enumerate(("win", "high", "conditional")):
        if i < 2:
            diff = (bb[:, i] - aa[:, i]) / (len(a) * len(ROLES))
            avg = (b[:, i] - a[:, i]).mean() / len(ROLES)
        else:
            diff = bb[ok, 1] / bb[ok, 0] - aa[ok, 1] / aa[ok, 0]
            avg = b[:, 1].sum() / b[:, 0].sum() - a[:, 1].sum() / a[:, 0].sum()
        out[key] = {
            "mean": float(avg),
            "interval": np.quantile(diff, [0.025, 0.975]).tolist(),
            "valid": len(diff),
        }
    return out


def results():
    check()
    raw = {k: validate_arm(k) for k in ARMS}
    final = {k: validate_arm(k, RANK) for k in ARMS}
    for arm in ARMS:
        if final[arm]["rank"]["source"] != raw[arm]["actors"] or any(
            final[arm][k] != v for k, v in raw[arm].items() if k != "actors"
        ):
            raise ValueError("ranked model used different joint update")
    control = report(root=ROOT, sweep=SCHEDULE)
    tuned = report(root=RANK, sweep=SCHEDULE)
    original = json.loads((RANDOM / "report.json").read_text())
    cover = json.loads((COVER / "report.json").read_text())
    for x in (original, cover, control):
        if (
            x["eval"]["instinct"] != tuned["eval"]["instinct"]
            or x["knots_sha256"] != tuned["knots_sha256"]
        ):
            raise ValueError("inconsistent references")
    folders = {"instinct": RANDOM / "eval-instinct"}
    groups = {
        "random": (RANDOM, original),
        "cover": (COVER, cover),
        "matched": (ROOT, control),
        "rank": (RANK, tuned),
    }
    for name, (root, summary) in groups.items():
        for arm in ARMS:
            p = root / ("eval-" + arm)
            if check_manifest(p, "eval", EVAL) != summary["eval"][arm] or summary[
                "eval"
            ][arm] != [
                tuned["eval"]["instinct"][0],
                *[digest(w) for w in weights(root / arm)],
            ]:
                raise ValueError("unequal evaluation source")
            folders[name + "_" + arm] = p
    rows = {name: {} for name in folders}
    checks = {}
    differences = {}
    pairs_list = [
        ("instinct", "rank_pulse"),
        ("rank_win", "rank_pulse"),
        ("matched_win", "matched_pulse"),
        ("instinct", "matched_pulse"),
    ]
    for arm in ARMS:
        pairs_list.extend(
            [
                (l + "_" + arm, r + "_" + arm)
                for l, r in [
                    ("random", "matched"),
                    ("cover", "matched"),
                    ("matched", "rank"),
                ]
            ]
        )
    for role in ROLES:
        c = control["roles"][role]
        a = original["roles"][role]
        if (
            c["sweep"]["acts"] != a["sweep"]["acts"]
            or c["sweep"]["options"] != a["sweep"]["options"]
        ):
            raise ValueError("budget or act changed")
        checks[role] = {}
        for name, path in folders.items():
            k, arm = name.split("_") if name != "instinct" else ("matched", "instinct")
            rows[name][role], stats = assess(role, path, EVAL)
            if stats != groups[k][1]["roles"][role]["policies"][arm]:
                raise ValueError("old results changed")
            checks[role][name] = flow(path, role, EVAL)
        differences[role] = {}
        for left, right in pairs_list:
            x, y = rows[left][role], rows[right][role]
            differences[role][right + "_minus_" + left] = dict(
                paired(x, y, dimensions=AXES),
                conditional=conditional(x, y),
                **high_turnover(x, y),
            )
        for r in (control, tuned):
            # The default offline audit reports unrestricted reach, not the
            # matched reach. Keep both quantities explicitly distinct.
            coverage = r["roles"][role]["coverage_audit"]
            coverage["unrestricted_types"] = coverage.pop("planned_types")
            coverage["matched_types"] = c["sweep"]["distinct_cards"]
    return {
        "joint": control,
        "ranked": tuned,
        "ranked_vs_joint_rules": head_effect(),
        "rank_fit": {k: v["rank"] for k, v in final.items()},
        "confirmation": probe(),
        "transfer": crosscheck(),
        "by_role": differences,
        "pooled": {
            right + "_minus_" + left: cluster(rows[left], rows[right])
            for left, right in pairs_list
        },
        "flow": checks,
    }
