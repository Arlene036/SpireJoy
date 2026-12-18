"""Compare active-reuse PPO against its identical ordinary and win-only controls."""

import argparse
import json
import sys
from pathlib import Path

import axis_views
import flux_fit
import horizon_choices
import loom_views
import prism_package
import prism_report
import relay_fit
import relay_views
from axis_rollout import OPENINGS
from duet_play import main
from horizon_report import paired_mean
from relay_trace import BINARY
from soft_fit import actor_files
from span_latency import FIELDS
from v9_collect import ROLES, digest
from weave_capture import ROOT
from weave_eval import assess, collect
from weave_fit import FIT, validate
from weave_trial import DEV, POLICIES, verify

NAMES = {
    "rules": "Weave",
    "flux": "Flux",
    "binary": "纯胜负",
    "relay": "Relay",
    "instinct": "原版 Instinct",
    "parent": "纯胜负起点",
}
OBSERVED = ("relay", "binary", "flux", "weave")


def files():
    return {k: verify("weave" if k == "rules" else k)[1][-1] for k in NAMES}


def run(folder, role, opening, *, full=False):
    g = loom_views.run(folder, role, opening, full=True, allowed=("weave",))
    if full:
        return g
    meta = json.loads((folder / "summary.json").read_text())
    for stem in ("weave_reward", "flux_reward", "relay_trace", "span_trace"):
        if (
            digest(Path(__file__).with_name(stem + ".py"))
            != meta["config"]["sources"][stem]
        ):
            raise ValueError("scorer mismatch")
    from pulse_reward import Pulse

    p = Pulse(role)
    x = assess(role, opening, actor_files(folder), g)
    return {
        "policy": "weave",
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "fixed_score": p.target(g),
        "proxy_high": bool(x["high"]),
        "activity": x["activity"],
        "repeated_pair": bool(x["exact_pair"]),
        "terminal_reward": x["reward"],
    }


def training(k):
    if k == "flux":
        return flux_fit.validate()
    return validate() if k == "weave" else relay_fit.validate(k)


def probes():
    return {k: collect(k, 1) for k in OBSERVED}


def report():
    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag="weave",
        labels=OBSERVED,
        policies_to_run=POLICIES,
        validated=training,
        check=verify,
        menu_files=files,
        observe=relay_views.observe,
        fields=(*FIELDS, "embedded_supply"),
        source_panel=OPENINGS,
        extra_comparisons=(("weave", "relay"), ("weave", "flux")),
    )
    if d["training"]["weave"]["training"] != d["training"]["relay"]["training"]:
        raise ValueError("training comparison mismatch")
    data = probes()
    d["observer"] = digest(BINARY)
    for k, x in data.items():
        for role in ROLES:
            a = d["roles"][role]["policies"][k]
            if (
                x["roles"][role]["won"] != a["wins"]
                or sum(row["high"] for row in x["rows"][role]) != a["high"]
            ):
                raise ValueError("probe differs from ordinary panel")
            a["reuse"] = x["roles"][role]
    for k in ("binary", "relay", "flux"):
        for field in ("activity", "reward", "exact_pair", "reused"):
            d["paired"]["weave_vs_" + k][field] = paired_mean(
                data[k]["rows"], data["weave"]["rows"], field
            )
    (ROOT / "report.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def review(
    *,
    root=ROOT,
    policies=POLICIES,
    check=verify,
    names=NAMES,
    tag="weave",
    data=None,
    dev=DEV,
):
    if data is None:
        data = probes()

    def describe(g, role):
        row = axis_views.describe(g, role)
        row["delay"] = None
        return row

    axis_views.review(
        root=root,
        dev=dev,
        policies=policies,
        check=check,
        names=names,
        tag=tag,
        describe_game=describe,
        extra=[
            ("won:a.won,", "won:a.won,delay:a.delay&&a.delay[2]>0,"),
            (
                "两边都赢</option>",
                '两边都赢</option><option value="delay">左侧同一对牌再配合</option>',
            ),
            (
                " if(g.waves.length){",
                """ if(g.delay&&g.won){
  const [d,damage,pair,fresh]=g.delay
  add(p,'p','主动联动分 '+d.toFixed(3)+' · 重复供给或受益所关联的实际损血 '+damage+' · 同一对牌再配合 '+pair+' · 其中延迟部分合计 '+fresh)
  add(p,'small','后二项分别是重复联动输出的子集，可能重叠。只看末两场首领战，关联不代表因果。各策略按同一口径复算。')
 }
 if(g.waves.length){""",
            ),
        ],
    )
    page = root / "review.html"
    first, part = page.read_text().split('<script id="data" type="application/json">')
    payload, last = part.split("</script>", 1)
    d = json.loads(payload)
    if d["seeds"] != list(dev):
        raise ValueError("wrong panel")
    for k, x in data.items():
        for role in ROLES:
            for game, obs in zip(d["games"][k][role], x["rows"][role], strict=True):
                if obs["won"] != game["won"] or obs["high"] != game["high"]:
                    raise ValueError("wrong assessment")
                game["delay"] = [
                    obs["activity"],
                    obs["mass"]["active"],
                    obs["mass"]["pair"],
                    obs["mass"]["fresh_active"],
                ]
    text = json.dumps(
        d, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    page.write_text(
        first + '<script id="data" type="application/json">' + text + "</script>" + last
    )


def aggregate():
    from horizon_report import public_training
    from weave_checks import forks
    from weave_repeat import report as repeated

    def load(name):
        return json.loads((ROOT / f"{name}.json").read_text())

    d = load("report")
    d["training"] = public_training(d["training"])
    d["direction"] = load("direction")
    d["generalization"] = load("generalization-128")
    source = d["training"]["weave"]["training"]["fingerprint"]
    if (
        d["direction"]["fingerprint"] != source
        or d["generalization"]["training_fingerprint"] != source
    ):
        raise ValueError("wrong gradient cohort")
    d["pair_control"] = {tag: repeated(tag) for tag in POLICIES}
    d["forks"] = {}
    d["context"] = {}
    for tag in ("binary", "weave"):
        d["forks"][tag] = forks(tag)
        x = load("context-" + tag)
        if x["actor"] != d["actors"][tag][-1]:
            raise ValueError("wrong context actor")
        d["context"][tag] = x
    (ROOT / "public.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def package():
    docs = [
        Path(s)
        for s in (
            "WEAVE.md",
            "WEAVE_METHODS.md",
            "RELAY_VIDEO.md",
            "../LICENSE",
            "../NOTICE",
            "results/weave.json",
        )
    ]
    prism_package.bundle(
        root=ROOT,
        dev=DEV,
        labels=("weave",),
        runner=run,
        name="Weave",
        files=[*docs, ROOT / "review.html", ROOT / "choices.html", ROOT / "forks.html"],
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, FIT)
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument(
            "view", choices=["choices", "report", "review", "aggregate", "package"]
        )
        v = cli.parse_args().view
        if v == "choices":
            horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
        else:
            {
                "report": report,
                "review": review,
                "aggregate": aggregate,
                "package": package,
            }[v]()
