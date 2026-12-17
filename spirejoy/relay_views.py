"""Matched second-step reports, offline diagnostics and tested local bundle."""

import argparse
import json
import sys
from pathlib import Path

import axis_views
import horizon_choices
import loom_views
import prism_package
import prism_report
from axis_rollout import OPENINGS
from duet_play import main
from relay_cache import ROOT
from relay_engine import audit, profile, supply
from relay_fit import ARMS, FIT, validate
from relay_trial import DEV, POLICIES, verify, weights
from span_latency import FIELDS
from v2_blind import name
from v9_collect import CAL, ROLES
from v9_collect import ROOT as SOURCE
from vector_report import games

NAMES = {
    "rules": "Relay",
    "binary": "纯胜负",
    "continued": "规则续训",
    "instinct": "原版 Instinct",
    "parent": "纯胜负起点",
    "prev_rule": "规则起点",
}


def files():
    return {k: weights("relay" if k == "rules" else k)[-1] for k in NAMES}


def run(folder, role, opening, *, full=False):
    return loom_views.run(folder, role, opening, full=full, allowed=tuple(ARMS))


def describe(g, role):
    row = axis_views.describe(g, role)
    row["support"] = []
    if g["won"]:
        for j, key in enumerate(sorted(g["bosses"], key=int)):
            b = g["bosses"][key]
            # Names are for the local review only and are decoded after scoring.
            matches = {}
            supply(b, detail=matches)
            names = {a[1]: name(a[2]) for _, (*_, a) in b["events"] if a[0] == "play"}
            for uid, turns in matches.items():
                row["support"].append(
                    [
                        j,
                        names[uid],
                        [[t, round(a, 2)] for t, a in sorted(turns.items())],
                    ]
                )
    return row


def review():
    axis_views.review(
        root=ROOT,
        dev=DEV,
        policies=POLICIES,
        check=verify,
        names=NAMES,
        tag="relay",
        describe_game=describe,
        extra=[
            ("won:a.won,", "won:a.won,support:a.support.length>0,"),
            (
                "两边都赢</option>",
                '两边都赢</option><option value="support">左侧同一张牌多回合供给</option>',
            ),
            (
                " if(g.waves.length){",
                """ if(g.support.length){
  const b=section(p,'同一张牌在不同回合帮其他牌打出伤害')
  for(const [j,card,turns] of g.support)line(b,g.battles[j][0]+' · '+card,turns.map(([t,n])=>'第 '+t+' 回合  '+n).join(' ／ '))
  add(b,'small','一行是一张实体牌。每次伤害由供给牌平分。只列至少两个回合向其他非生成牌提供资源，且最终打出伤害的记录。数字表示分摊值，不能推断拿掉这张牌会少打多少伤害。')
 }
 if(g.waves.length){""",
            ),
        ],
    )


def observe(start, values, role, logs):
    logs = list(logs)
    axis_views.observe(start, values, role, logs)
    profiles = list(map(profile, logs))
    counts = audit(profiles)
    if counts["wins"] != values["wins"]:
        raise ValueError("misaligned supply probe")
    values["supply"] = counts
    for row, stats in zip(start, profiles, strict=True):
        row["embedded_supply"] = stats["embedded"] if stats else 0.0


def report():
    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag="relay",
        labels=tuple(ARMS),
        policies_to_run=POLICIES,
        validated=validate,
        check=verify,
        menu_files=files,
        observe=observe,
        fields=(*FIELDS, "embedded_supply"),
        source_panel=OPENINGS,
        extra_comparisons=(
            ("continued", "binary"),
            ("continued", "prev_rule"),
            ("binary", "parent"),
            ("relay", "parent"),
            ("continued", "relay"),
        ),
    )
    if any(
        d["training"][label]["training"]["source"][1:4]
        != d["actors"]["parent" if source == "binary" else "prev_rule"]
        for label, (source, _) in ARMS.items()
    ):
        raise ValueError("unmatched parent")
    d["supply_calibration"] = {
        role: audit(map(profile, games(SOURCE / "cal", role, CAL))) for role in ROLES
    }
    (ROOT / "report.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def package():
    docs = map(
        Path,
        (
            "RELAY_USAGE.md",
            "RELAY.md",
            "RELAY_VIDEO.md",
            "../LICENSE",
            "../NOTICE",
            "results/relay.json",
        ),
    )
    prism_package.bundle(
        root=ROOT,
        model_root=FIT,
        dev=DEV,
        labels=tuple(ARMS),
        runner=run,
        name="Relay",
        files=[*docs, ROOT / "choices.html", ROOT / "review.html"],
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, FIT / "relay")
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("view", choices=["choices", "review", "report", "package"])
        view = cli.parse_args().view
        if view == "choices":
            horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
        else:
            {"report": report, "review": review, "package": package}[view]()
