"""Local inference, paired diagnostics, replayable review and release checks."""

import argparse
import json
import sys
from pathlib import Path

import horizon_choices
import prism_package
import prism_report
import prism_views
from duet_play import main
from horizon_play import run as replay
from loom_fit import LABELS, validate
from loom_probe import FIELDS, observe, trace
from loom_reward import Loom
from loom_trial import DEV, POLICIES, ROOT, verify, weights
from prism_collect import actors
from v2_blind import name
from v9_collect import digest

NAMES = {**prism_views.NAMES, "rules": "Loom"}


def files():
    return {
        k: actors()[-1] if k == "parent" else weights("loom" if k == "rules" else k)[-1]
        for k in NAMES
    }


def run(folder, role, opening, *, full=False, allowed=LABELS):
    d = json.loads((folder / "summary.json").read_text())
    for src in ("loom_reward", "delta_data", "v9_score"):
        if digest(Path(__file__).with_name(src + ".py")) != d["config"]["sources"][src]:
            raise ValueError("scorer changed")
    g = replay(folder, role, opening, full=True, allowed=allowed)
    if full:
        return g
    rule = Loom(role)
    w, r, q, u = rule.terms(g)
    s = rule.base.target(g)
    return {
        "policy": d["label"],
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "fixed_score": s,
        "proxy_high": s >= rule.base.reference["cut"],
        "quality": q,
        "redraw_chain": u,
        "terminal_reward": w if d["label"] == "binary" else r,
    }


def describe(g, role):
    row = prism_views.describe(g, role)
    links, share = trace(g)
    row["links"] = [(name(a) + " → " + name(b), x, y) for a, b, x, y in links]
    strict, _ = trace(g, True)
    row["strict"] = [name(a) + " → " + name(b) for a, b, _, late in strict if late]
    row["share"] = round(share * 100, 1)
    return row


def review(
    *,
    root=ROOT,
    dev=DEV,
    policies=POLICIES,
    check=verify,
    names=NAMES,
    tag="loom",
    describe_game=describe,
    extra=(),
):
    edits = [
        (
            "左侧重抽再打</option>",
            '左侧重抽再打</option><option value="chain">左侧跨战配合</option><option value="later">左侧后期出现</option>',
        ),
        (
            "won:a.won,",
            "won:a.won,chain:a.links.some(x=>x[2]),later:a.links.some(x=>x[2]&&!x[1]),",
        ),
        (
            " if(g.follow.length)",
            """ if(g.links.length){
  const b=section(p,'两场首领战都出现的配合 · 关联伤害占比至少 '+g.share+'%')
  for (const [pair,early,late] of g.links)line(b,pair,[early?'最初三战':'',late?'双首领前三战':'','两场首领战'].filter(Boolean).join(' · '))
  add(b,'p','不含战斗内生成牌、且在首领前三战也出现的配合 · '+(g.strict.join('，')||'没有记录'))
  add(b,'small','箭头表示在同回合的有效伤害路径中观测到的直接关联。只列两场末幕首领战都有的关系，多个配合共用的一次伤害只计一次。')
 }
 if(g.follow.length)""",
        ),
        ("片段不单独加分。", "训练奖励另计重抽后再次出伤或帮助其他牌出伤的部分。"),
    ]
    prism_views.review(
        root=root,
        dev=dev,
        policies=policies,
        check=check,
        names=names,
        tag=tag,
        describe_game=describe_game,
        extra_edits=(*edits, *extra),
    )


def report():
    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag="loom",
        labels=LABELS,
        policies_to_run=POLICIES,
        validated=validate,
        check=verify,
        menu_files=files,
        observe=observe,
        fields=FIELDS,
    )
    d["support"] = json.loads((ROOT / "support.json").read_text())
    d["exposure"] = json.loads((ROOT / "exposure.json").read_text())
    d["ranks"] = json.loads((ROOT / "ranking.json").read_text())
    if d["ranks"]["weights"] != d["fixed"]["weights"]:
        raise ValueError("different ranking actors")
    stats = d["training"]["loom"]["training"]["stats"]
    if any(
        d["ranks"]["fit"]["counts"][k] != stats[k]
        for k in ("menus", "pairs", "win_pairs", "rule_pairs")
    ):
        raise ValueError("training pair mismatch")
    (ROOT / "report.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def package():
    docs = [
        Path(s)
        for s in (
            "LOOM_USAGE.md",
            "LOOM.md",
            "LOOM_VIDEO.md",
            "../LICENSE",
            "../NOTICE",
            "results/loom.json",
        )
    ]
    prism_package.bundle(
        root=ROOT,
        dev=DEV,
        labels=LABELS,
        runner=run,
        name="Loom",
        files=[*docs, ROOT / "choices.html", ROOT / "review.html"],
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, ROOT / "loom")
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("view", choices=["choices", "report", "review", "package"])
        view = cli.parse_args().view
        if view == "choices":
            horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
        else:
            {"report": report, "review": review, "package": package}[view]()
