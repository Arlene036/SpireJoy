"""Historical replays, full-coverage pair, local browser views and archive."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import horizon_choices
import loom_views
import prism_package
import prism_report
from duet_play import main
from prism_collect import actors
from span_data import ROOT
from span_fit import LABELS, validate
from span_latency import FIELDS, observe, summary
from span_trial import CONTROLS, DEV, POLICIES, verify
from v9_collect import ACTOR, ROLES, digest

NAMES = {
    "rules": "Span",
    "binary": "纯胜负 · 全量",
    "sampled_rule": "规则 · 抽样",
    "sampled_win": "纯胜负 · 抽样",
    "instinct": "原版 Instinct",
    "parent": "训练起点",
}


def files():
    return {
        k: actors()[-1]
        if k == "parent"
        else verify("span" if k == "rules" else k)[1][-1]
        for k in NAMES
    }


def run(folder, role, opening, *, full=False):
    return loom_views.run(folder, role, opening, full=full, allowed=LABELS)


def describe(g, role):
    row = loom_views.describe(g, role)
    row["deckKey"] = sha256(json.dumps(sorted(g["deck"])).encode()).hexdigest()
    row["gaps"] = []
    for j, x in enumerate(summary(g)):
        for t, n, r in x["windows"]:
            if n / x["loss"] >= 0.10:
                row["gaps"].append([j, t, n, x["loss"], r])
    return row


def review(
    *,
    root=ROOT,
    dev=DEV,
    policies=POLICIES,
    check=verify,
    names=NAMES,
    tag="span",
    describe_game=describe,
    additions=(),
):
    extra = [
        (
            "won:a.won,",
            "won:a.won,gaps:a.gaps.length>0,same:a.won&&b.won&&a.deckKey===b.deckKey,flip:a.won&&b.won&&a.deckKey===b.deckKey&&a.high!==b.high,",
        ),
        (
            "两边都赢</option>",
            '两边都赢</option><option value="same">两边都赢，牌名与升级相同</option><option value="flip">同牌同升级都赢，仅一侧高分</option>',
        ),
        (
            "左侧后期出现</option>",
            '左侧后期出现</option><option value="gaps">左侧出牌后仍有大额伤害</option>',
        ),
        (
            " if(g.links.length){",
            """ if(g.gaps.length){
  const b=section(p,'当回合最后一张牌结算后，敌人继续损血')
  for(const [j,t,n,total,r] of g.gaps)line(b,g.battles[j][0]+' · 第 '+t+' 回合',n+' / '+total+' 伤害 · 本轮补给后使用 '+r+' 次')
  add(b,'small','合计达到该战敌方损血的 10% 才列出。补给指额外抽到后打出，或弃掉后自动打出。记录时序，不能据此推断伤害来源。')
 }
 if(g.links.length){""",
        ),
    ]
    loom_views.review(
        root=root,
        dev=dev,
        policies=policies,
        check=check,
        names=names,
        tag=tag,
        describe_game=describe_game,
        extra=(*extra, *additions),
    )


def report():
    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag="span",
        labels=LABELS,
        policies_to_run=POLICIES,
        validated=validate,
        check=verify,
        menu_files=files,
        observe=observe,
        fields=FIELDS,
        extra_comparisons=(
            ("span", "sampled_rule"),
            ("binary", "sampled_win"),
            ("sampled_rule", "sampled_win"),
        ),
    )
    old = json.loads(Path("results/loom.json").read_text())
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
    for prior, k in zip(("loom", "binary"), ("span", "binary"), strict=True):
        if (
            d["training"][k]["training"]["fingerprint"]
            != old["training"][prior]["training"]["fingerprint"]
        ):
            raise ValueError("different basis")
    d["detailed"] = {}
    for label in POLICIES:
        e = json.loads((ROOT / ("trace-" + label + ".json")).read_text())
        if e["actors"] != d["actors"][label] or e["simulator"] != digest(ACTOR):
            raise ValueError("different trace or actors")
        for hero in ROLES:
            x = d["roles"][hero]["policies"][label]
            y = e["roles"][hero]
            if y["wins"] != x["wins"] or y.get("runs", 0) != x["gaps"]["large_tail"]:
                raise ValueError("different tail samples")
        d["detailed"][label] = e
    for field in ("exposure", "ranks", "switch"):
        d[field] = json.loads((ROOT / (field + ".json")).read_text())
    if (
        d["exposure"]["starts_per_hero"] != 48
        or d["ranks"]["weights"] != old["fixed"]["weights"]
    ):
        raise ValueError("wrong exposure panel or rank models")
    if d["ranks"]["fit"] != old["ranks"]["fit"]:
        raise ValueError("ranking on fit changed")
    for label in ("fit", "new_endings"):
        if d["switch"][label]["inputs"] != d["ranks"][label]["inputs"]:
            raise ValueError("unmatched continuation panel")
    d["sampled_support"] = old["support"]
    d["reports"] = {"sampled": "results/loom.json"}
    (ROOT / "report.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def supplement():
    """Attach the prospectively separated follow-up without changing pilot metrics."""
    base = ROOT / "report.json"
    d = json.loads(base.read_text())
    fresh = json.loads((ROOT / "confirm-fit.json").read_text())
    changed = json.loads((ROOT / "shift.json").read_text())
    stats = d["training"]["span"]["training"]["stats"]
    if (
        changed["prefix"] != fresh["actors"]
        or changed["suffix"] != d["actors"]["span"]
        or changed["simulator"] != fresh["programs"][1]
        or fresh["programs"][0] != d["training"]["span"]["config"]["fork"]
        or any(
            fresh["counts"][k] != stats[k]
            for k in ("rule_pairs", "win_pairs", "menus", "options")
        )
        or any(changed["counts"][k] != stats[k] for k in ("menus", "options"))
        or changed["counts"]["paths"] != stats["suffix"]
    ):
        raise ValueError("unmatched follow-up")
    d["followup"] = {"replication": fresh, "updated_towers": changed}
    base.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def package():
    docs = map(
        Path,
        (
            "SPAN_USAGE.md",
            "SPAN.md",
            "SPAN_VIDEO.md",
            "../LICENSE",
            "../NOTICE",
            "results/span.json",
        ),
    )
    prism_package.bundle(
        root=ROOT,
        dev=DEV,
        labels=LABELS,
        runner=run,
        name="Span",
        files=[*docs, ROOT / "choices.html", ROOT / "review.html"],
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, ROOT / "span")
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument(
            "view", choices=["choices", "review", "report", "package", "supplement"]
        )
        view = cli.parse_args().view
        if view == "choices":
            horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
        else:
            {
                "report": report,
                "review": review,
                "package": package,
                "supplement": supplement,
            }[view]()
