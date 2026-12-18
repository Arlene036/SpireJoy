"""Paired same-start comparisons and local release for the two fork arms."""

import argparse
import json
import sys
from pathlib import Path

import chord_breadth
import chord_repeat
import horizon_choices
import junction_fit
import junction_guard
import loom_views
import prism_package
import prism_report
import relay_views
import weave_views
from axis_rollout import OPENINGS
from chord_coverage import exposure
from chord_echo import echo
from chord_extend import ROOT
from chord_fit import LABELS, validate
from chord_trial import DEV, NAMES, POLICIES, menu_files, verify, weights
from duet_play import main
from horizon_report import paired_mean, public_training
from relay_trace import BINARY
from soft_fit import actor_files
from span_latency import FIELDS
from v9_collect import ROLES, digest
from weave_checks import context
from weave_eval import assess, collect

OBSERVED = POLICIES[1:]
MATCHED = (("chord", "junction"), ("junction", "victory"), ("binary", "victory"))


def run(folder, role, opening, *, full=False):
    g = loom_views.run(folder, role, opening, full=True, allowed=LABELS)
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

    x = assess(role, opening, actor_files(folder), g)
    return {
        "policy": meta["label"],
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "fixed_score": Pulse(role).target(g),
        "proxy_high": bool(x["high"]),
        "activity": x["activity"],
        "repeated_pair": bool(x["exact_pair"]),
        "terminal_reward": x["reward"] if meta["label"] == "chord" else int(g["won"]),
    }


def training(k):
    return validate(k) if k in LABELS else junction_fit.validate(k)


def contexts():
    for k in OBSERVED:
        result = context(k, get_weights=weights)
        (ROOT / f"context-{k}.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )


def observe(start, values, role, logs):
    games = list(logs)
    relay_views.observe(start, values, role, games)
    values["echo"] = echo(games, start)


def report():
    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag="chord",
        labels=OBSERVED,
        policies_to_run=POLICIES,
        validated=training,
        check=verify,
        menu_files=menu_files,
        observe=observe,
        fields=(*FIELDS, "embedded_supply"),
        source_panel=OPENINGS,
        extra_comparisons=MATCHED,
    )
    if any(
        t["training"] != d["training"]["binary"]["training"]
        for t in d["training"].values()
    ):
        raise ValueError("training comparison mismatch")
    d["training"] = public_training(d["training"])
    d["exports"] = json.loads((ROOT / "exports.json").read_text())
    for k in LABELS:
        if d["exports"][k]["actor"] != d["actors"][k][-1]:
            raise ValueError("export audit does not match actor")
    d["forks"] = json.loads((ROOT / "audit.json").read_text())
    d["recheck"] = chord_repeat.compare(d["forks"]["streams"])
    if d["forks"]["actors"] != {k: v[-1] for k, v in d["actors"].items()}:
        raise ValueError("wrong diagnostic actor")
    d["exposure"] = exposure()
    d["breadth"] = chord_breadth.measure()
    d["observer"] = digest(BINARY)
    d["context"] = {}
    data = {}
    for k in OBSERVED:
        c = json.loads((ROOT / f"context-{k}.json").read_text())
        if c["actor"] != d["actors"][k][-1]:
            raise ValueError("wrong context actor")
        d["context"][k] = c
        guard = junction_guard.collect(k, check=verify, dev=DEV)
        x = data[k] = collect(k, 1, checker=verify, root=ROOT, dev=DEV)
        for role in ROLES:
            a = d["roles"][role]["policies"][k]
            if (
                x["roles"][role]["won"] != a["wins"]
                or guard[role]["wins"] != a["wins"]
                or sum(row["high"] for row in x["rows"][role]) != a["high"]
            ):
                raise ValueError("probe differs from ordinary panel")
            a["reuse"] = x["roles"][role]
            a["guard"] = guard[role]
    for tag, other in (*MATCHED, ("chord", "binary")):
        for field in ("activity", "reward", "exact_pair", "reused"):
            d["paired"][tag + "_vs_" + other][field] = paired_mean(
                data[other]["rows"], data[tag]["rows"], field
            )
    (ROOT / "report.json").write_text(
        json.dumps(d, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    weave_views.review(
        root=ROOT,
        policies=POLICIES,
        check=verify,
        names=NAMES,
        tag="chord",
        data=data,
        dev=DEV,
    )


def package():
    docs = [
        Path(s)
        for s in (
            "CHORD.md",
            "CHORD_METHODS.md",
            "WEAVE_METHODS.md",
            "../LICENSE",
            "../NOTICE",
            "results/chord.json",
        )
    ]
    if digest(docs[-1]) != digest(ROOT / "report.json"):
        raise ValueError("stale results")
    prism_package.bundle(
        root=ROOT,
        dev=DEV,
        labels=LABELS,
        runner=run,
        name="Chord",
        files=[*docs, ROOT / "review.html", ROOT / "choices.html", ROOT / "forks.html"],
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, ROOT / "chord")
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("view", choices=["choices", "contexts", "report", "package"])
        v = cli.parse_args().view
        if v == "choices":
            horizon_choices.generate(root=ROOT, policies=menu_files, labels=NAMES)
        else:
            {"report": report, "contexts": contexts, "package": package}[v]()
