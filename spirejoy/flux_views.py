"""Compare delayed-credit PPO against its identical ordinary and win-only controls."""

import argparse
import json
import sys
from pathlib import Path

import axis_views
import horizon_choices
import loom_views
import prism_package
import prism_report
import relay_fit
import relay_views
from axis_rollout import OPENINGS
from duet_play import main
from flux_eval import collect, measure
from flux_fit import FIT, validate
from flux_observe import ROOT
from flux_trial import DEV, POLICIES, verify
from horizon_report import paired_mean
from relay_trace import BINARY
from soft_fit import actor_files
from span_latency import FIELDS
from v9_collect import ROLES, digest

NAMES = {
    "rules": "Flux",
    "binary": "纯胜负",
    "relay": "Relay",
    "instinct": "原版 Instinct",
    "parent": "纯胜负起点",
}
OBSERVED = ("relay", "binary", "flux")


def files():
    return {k: verify("flux" if k == "rules" else k)[1][-1] for k in NAMES}


def run(folder, role, opening, *, full=False):
    g = loom_views.run(folder, role, opening, full=True, allowed=("flux",))
    if full:
        return g
    meta = json.loads((folder / "summary.json").read_text())
    for stem in ("flux_reward", "relay_trace", "span_trace"):
        if (
            digest(Path(__file__).with_name(stem + ".py"))
            != meta["config"]["sources"][stem]
        ):
            raise ValueError("scorer mismatch")
    from pulse_reward import Pulse

    p = Pulse(role)
    x = measure(role, opening, actor_files(folder), g)
    return {
        "policy": "flux",
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "fixed_score": p.target(g),
        "proxy_high": bool(x["high"]),
        "delayed": x["delayed"],
        "terminal_reward": x["adjusted"],
    }


def training(k):
    return validate() if k == "flux" else relay_fit.validate(k)


def probes():
    return {k: collect(k, 1) for k in OBSERVED}


def report():
    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag="flux",
        labels=OBSERVED,
        policies_to_run=POLICIES,
        validated=training,
        check=verify,
        menu_files=files,
        observe=relay_views.observe,
        fields=(*FIELDS, "embedded_supply"),
        source_panel=OPENINGS,
        extra_comparisons=(("flux", "relay"), ("relay", "binary")),
    )
    if d["training"]["flux"]["training"] != d["training"]["relay"]["training"]:
        raise ValueError("training comparison mismatch")
    data = probes()
    d["observer"] = digest(BINARY)
    for k, x in data.items():
        for role in ROLES:
            a = d["roles"][role]["policies"][k]
            if (
                x["roles"][role]["wins"] != a["wins"]
                or sum(row["high"] for row in x["rows"][role]) != a["high"]
            ):
                raise ValueError("probe differs from ordinary panel")
            a["delay"] = x["roles"][role]
    for k in ("binary", "relay"):
        for field in ("ordinary", "adjusted", "delayed"):
            d["paired"]["flux_vs_" + k][field] = paired_mean(
                data[k]["rows"], data["flux"]["rows"], field
            )
    (ROOT / "report.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def review():
    data = probes()

    def describe(g, role):
        row = axis_views.describe(g, role)
        row["delay"] = None
        return row

    axis_views.review(
        root=ROOT,
        dev=DEV,
        policies=POLICIES,
        check=verify,
        names=NAMES,
        tag="flux",
        describe_game=describe,
        extra=[
            ("won:a.won,", "won:a.won,delay:a.delay&&a.delay[0]>0,"),
            (
                "两边都赢</option>",
                '两边都赢</option><option value="delay">左侧延迟兑现</option>',
            ),
            (
                " if(g.waves.length){",
                """ if(g.delay&&g.won){
  const [d,damage,change]=g.delay
  add(p,'p','延迟兑现分 '+d.toFixed(3)+' · 匹配到的实际损血 '+damage+' · 改用延迟规则多得 '+change.toFixed(3))
  add(p,'small','同一目标的状态实例在不同回合与伤害数值吻合。仅为日志关联。各策略按同一口径复算，只有 Flux 在训练中使用此项。')
 }
 if(g.waves.length){""",
            ),
        ],
    )
    page = ROOT / "review.html"
    first, part = page.read_text().split('<script id="data" type="application/json">')
    payload, last = part.split("</script>", 1)
    d = json.loads(payload)
    if d["seeds"] != list(DEV):
        raise ValueError("wrong panel")
    for k, x in data.items():
        for role in ROLES:
            for game, obs in zip(d["games"][k][role], x["rows"][role], strict=True):
                if obs["won"] != game["won"] or obs["high"] != game["high"]:
                    raise ValueError("wrong assessment")
                game["delay"] = [
                    obs["delayed"],
                    obs["bound"],
                    obs["adjusted"] - obs["ordinary"],
                ]
    text = json.dumps(
        d, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    page.write_text(
        first + '<script id="data" type="application/json">' + text + "</script>" + last
    )


def package():
    docs = [
        Path(s)
        for s in (
            "FLUX.md",
            "RELAY_DESIGN.md",
            "RELAY_VIDEO.md",
            "../LICENSE",
            "../NOTICE",
            "results/flux.json",
        )
    ]
    prism_package.bundle(
        root=ROOT,
        dev=DEV,
        labels=("flux",),
        runner=run,
        name="Flux",
        files=[*docs, ROOT / "review.html", ROOT / "choices.html"],
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, FIT)
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("view", choices=["choices", "report", "review", "package"])
        v = cli.parse_args().view
        if v == "choices":
            horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
        else:
            {"report": report, "review": review, "package": package}[v]()
