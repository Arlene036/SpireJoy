"""Offline inspection and simulator replay. No feedback or human inputs."""

import argparse
import json
import sys
from pathlib import Path

import delta_views
import horizon_choices
import horizon_review
from delta_report import follow_through
from duet_play import main
from prism_collect import DEV, ROOT, actors
from prism_fit import LABELS
from prism_probe import ascent
from prism_trial import POLICIES, verify, weights
from v2_blind import name

NAMES = {
    "rules": "Prism",
    "binary": "纯胜负",
    "instinct": "原版 Instinct",
    "parent": "训练起点",
}


def run(folder, role, opening, *, full=False):
    return delta_views.run(folder, role, opening, full=full, allowed=LABELS)


def files():
    return {
        k: actors()[-1]
        if k == "parent"
        else weights("prism" if k == "rules" else k)[-1]
        for k in NAMES
    }


def views(view):
    if view == "choices":
        horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
    else:
        review()


def describe(g, role):
    row = horizon_review.story(g, role)
    row["clips"] = []
    row["follow"] = []
    if g["won"]:
        for j, key in enumerate(sorted(g["bosses"], key=int)):
            fight = g["bosses"][key]
            row["follow"].append(round(follow_through(fight) * 100, 1))
            samples = {}
            ascent(fight, samples)
            for axis, (t, sequence) in samples.items():
                caption = " → ".join(f"{name(card)} {loss}" for card, loss in sequence)
                row["clips"].append([axis, row["battles"][j][0], t, caption])
    return row


def review(
    *,
    root=ROOT,
    dev=DEV,
    policies=POLICIES,
    check=verify,
    names=NAMES,
    tag="prism",
    describe_game=describe,
    extra_edits=(),
):
    labels = {
        (tag if k == "rules" else k): v
        for k, v in names.items()
        if k != "parent" or k in policies
    }
    if set(labels) != set(policies):
        raise ValueError("unexpected policies")
    template = Path("horizon_review.html").read_text()
    old = next(s for s in template.splitlines() if s.startswith("const labels="))
    edits = [
        (old, "const labels=" + json.dumps(labels, ensure_ascii=False)),
        ("HORIZON", tag.upper()),
        ("'horizon'", repr(tag)),
        ("旧版对照没有逐战数据。", ""),
        (
            "左侧通关</option>",
            '左侧通关</option><option value="rise">左侧连续增伤</option><option value="steady">左侧同牌等额</option><option value="redraw">左侧重抽再打</option>',
        ),
        (
            "won:a.won}",
            "won:a.won,rise:a.clips.some(x=>x[0]==='rise'),steady:a.clips.some(x=>x[0]==='steady'),redraw:a.clips.some(x=>x[0]==='redraw')}",
        ),
        (
            " if(g.prior){",
            """ if(g.follow.length) add(p,'p','双首领战中，每回合首张出伤牌之后的手动出牌贡献了 '+g.follow.join('% 和 ')+'% 的敌方损血。')
 if(g.clips.length){
  add(p,'b','末幕战斗片段')
  for(const [kind,title,t,seq] of g.clips)line(p,({rise:'连续增伤',steady:'同牌等额',redraw:'重抽再打'})[kind],seq,title+' · 第 '+t+' 回合')
  add(p,'small','每次出牌合并实际伤害。可有其他牌穿插，同牌等额可包含不同副本。重抽再打要求同一张实体牌在两次出伤之间重新抽到。片段不单独加分。')
 }
 if(g.prior){""",
        ),
    ]
    for a, b in [*edits, *extra_edits]:
        if template.count(a) != 1:
            raise ValueError("unexpected review template")
        template = template.replace(a, b)
    horizon_review.generate(
        root=root,
        seeds=dev,
        policies=policies,
        verify=check,
        describe_game=describe_game,
        template=template,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, ROOT / "prism")
    else:
        p = argparse.ArgumentParser()
        p.add_argument("view", choices=["choices", "review"])
        views(p.parse_args().view)
