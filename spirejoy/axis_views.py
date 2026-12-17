"""Compare a 2 x 2 ablation of objective and pair supervision."""

import argparse
import json
import sys
from pathlib import Path

import horizon_choices
import loom_views
import prism_package
import prism_report
from axis_fit import LABELS, ROOT, validate
from axis_probe import audit, boundaries, compare
from axis_trial import CONTROLS, DEV, POLICIES, verify
from duet_play import main
from prism_collect import actors
from soft_fit import actor_files
from span_latency import FIELDS
from span_latency import observe as base_observe
from span_views import describe as base
from span_views import review as render
from v2_blind import name

NAMES = {
    "rules": "Axis",
    "binary": "纯胜负 · 无排序",
    "rank_rule": "规则 · 带排序",
    "rank_win": "纯胜负 · 带排序",
    "instinct": "原版 Instinct",
    "parent": "训练起点",
}


def files():
    paths = {"parent": actors()[-1]}
    for label in NAMES:
        if label == "parent":
            continue
        k = "axis" if label == "rules" else label
        if k in LABELS:
            validate(k)
            paths[label] = actor_files(ROOT / k)[-1]
        else:
            paths[label] = verify(k)[1][-1]
    return {k: paths[k] for k in NAMES}


def run(folder, role, opening, *, full=False):
    return loom_views.run(folder, role, opening, full=full, allowed=LABELS)


def describe(g, role):
    row = base(g, role)
    row["waves"] = []
    for (key, j, left, right), (other, k, a, b) in zip(
        boundaries(g), boundaries(g, True), strict=True
    ):
        if key != other or j != k:
            raise ValueError("different damage segments")
        shared, amounts = compare(left, right)
        strict, _ = compare(a, b)
        if shared:
            row["waves"].append(
                [
                    j,
                    key[1] + 1,
                    left["turn"],
                    right["turn"],
                    *amounts,
                    left["total"],
                    right["total"],
                    [
                        [name(x) + " → " + name(y), (x, y) in strict]
                        for x, y in sorted(shared)
                    ],
                ]
            )
    return row


def review(
    *,
    root=ROOT,
    dev=DEV,
    policies=POLICIES,
    check=verify,
    names=NAMES,
    tag="axis",
    describe_game=describe,
    extra=(),
):
    additions = [
        (
            "won:a.won,",
            "won:a.won,wave:a.waves.length>0,kept:a.waves.some(x=>x[8].some(y=>y[1])),",
        ),
        (
            "两边都赢</option>",
            '两边都赢</option><option value="wave">左侧换血条后重复配合</option><option value="kept">左侧换血条后重复配合，排除生成牌</option>',
        ),
        (
            " if(g.gaps.length){",
            """ if(g.waves.length){
  const b=section(p,'同一目标相邻两条血条都有的配合')
  for(const [j,i,u,v,x,y,a,c,pairs] of g.waves){
    line(b,g.battles[j][0]+' · 第 '+i+' → '+(i+1)+' 段','首次损血在第 '+u+'、'+v+' 回合 · 关联伤害 '+x+'/'+a+'、'+y+'/'+c)
    add(b,'p',pairs.map(([s,q])=>s+(q?' ★':'')).join('，'))
  }
  add(b,'small','★ 表示排除战斗内生成的两端后仍有此配合。数字按所有配合去重，同一击只计一次。仅供复盘。')
 }
 if(g.gaps.length){""",
        ),
    ]
    render(
        root=root,
        dev=dev,
        policies=policies,
        check=check,
        names=names,
        tag=tag,
        describe_game=describe_game,
        additions=[*additions, *extra],
    )


def observe(start, values, role, games):
    logs = list(games)
    base_observe(start, values, role, logs)
    values["waves"] = {"all": audit(logs), "exclude_generated": audit(logs, True)}
    if values["waves"]["all"]["wins"] != values["wins"]:
        raise ValueError("different sample")


def report():
    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag="axis",
        labels=LABELS,
        policies_to_run=POLICIES,
        validated=validate,
        check=verify,
        menu_files=files,
        observe=observe,
        fields=FIELDS,
        extra_comparisons=(
            ("axis", "rank_rule"),
            ("binary", "rank_win"),
            ("rank_rule", "rank_win"),
        ),
    )
    old = json.loads(Path("results/span.json").read_text())
    if old["dev"] != d["dev"] or any(
        old["actors"][v] != d["actors"][k] for k, v in CONTROLS.items()
    ):
        raise ValueError("wrong controls")
    for key, prior in CONTROLS.items():
        for role, c in d["roles"].items():
            for field in ("starts", "wins", "high", "picks", "link_counts"):
                if (
                    c["policies"][key][field]
                    != old["roles"][role]["policies"][prior][field]
                ):
                    raise ValueError("control drift")
    for k, prior in (("axis", "span"), ("binary", "binary")):
        if (
            d["training"][k]["training"] != old["training"][prior]["training"]
            or d["actors"][k][1] != old["actors"][prior][1]
        ):
            raise ValueError("changed data or combat weights")
    d["ranked_reference"] = "results/span.json"
    (ROOT / "report.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def package():
    docs = map(
        Path,
        (
            "AXIS_USAGE.md",
            "AXIS.md",
            "AXIS_VIDEO.md",
            "../LICENSE",
            "../NOTICE",
            "results/axis.json",
        ),
    )
    prism_package.bundle(
        root=ROOT,
        dev=DEV,
        labels=LABELS,
        runner=run,
        name="Axis",
        files=[*docs, ROOT / "choices.html", ROOT / "review.html"],
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, ROOT / "axis")
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("view", choices=["choices", "review", "report", "package"])
        view = cli.parse_args().view
        if view == "choices":
            horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
        else:
            {
                "report": report,
                "review": review,
                "package": package,
            }[view]()
