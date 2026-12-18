"""Release a paired policy trial and reproducible terminal receipts."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import chord_fit
import horizon_choices
import judge_fit
import loom_views
import prism_package
import prism_report
from axis_rollout import OPENINGS
from duet_play import main
from horizon_report import public_training
from joyrm import RewardModel
from judge_audit import held, observe
from judge_trial import DEV, NAMES, POLICIES, ROOT, files, verify, weights
from pulse_reward import Pulse
from v9_collect import digest
from weave_checks import context

LABELS = ("judge", "binary")


def portable(sources):
    result = {}
    for key, stamp in sources.items():
        if Path(key).is_absolute():
            if Path(key).parts[-2:] != ("joyrm", "model.json"):
                raise ValueError("unexpected absolute key")
            key = "joyrm/model.json"
        if key in result:
            raise ValueError("duplicate input")
        result[key] = stamp
    return result


def run(folder, role, opening, *, full=False):
    g = loom_views.run(folder, role, opening, full=True, allowed=LABELS)
    if full:
        return g
    meta = json.loads((folder / "summary.json").read_text())
    if meta["label"] == "judge":
        for p in ("joyrm/model.json", "joyrm/__init__.py", "v9_score.py"):
            if (
                digest(Path(__file__).parent / p)
                != portable(meta["config"]["scorer"])[p]
            ):
                raise ValueError("scorer changed")
    receipt = RewardModel().evaluate(g)
    pulse = Pulse(role)
    return {
        "policy": meta["label"],
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "proxy_high": pulse.target(g) >= pulse.reference["cut"],
        "joyrm": receipt,
        "terminal_reward": receipt["reward"]
        if meta["label"] == "judge"
        else int(g["won"]),
    }


def menus():
    horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
    for tag in LABELS:
        result = context(tag, get_weights=weights)
        (ROOT / f"context-{tag}.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )


def report():
    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag="judge",
        labels=POLICIES[1:],
        policies_to_run=POLICIES,
        validated=lambda k: (
            judge_fit.validate() if k == "judge" else chord_fit.validate(k)
        ),
        check=verify,
        menu_files=files,
        observe=observe,
        fields=("build_win", "combat_win", "joy_win", "payout"),
        source_panel=OPENINGS,
        extra_comparisons=(("judge", "chord"),),
    )
    if any(
        x["training"] != d["training"]["binary"]["training"]
        for x in d["training"].values()
    ):
        raise ValueError("different training samples")
    d["training"] = public_training(d["training"])
    cfg = d["training"]["judge"]["config"]
    cfg["scorer"] = portable(cfg["scorer"])
    d["held_reward_check"] = held()
    d["context"] = {}
    for tag in LABELS:
        x = json.loads((ROOT / f"context-{tag}.json").read_text())
        if x["actor"] != d["actors"][tag][-1]:
            raise ValueError("context mismatch")
        d["context"][tag] = x
    (ROOT / "report.json").write_text(
        json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def package():
    docs = [
        Path(s)
        for s in (
            "JUDGE.md",
            "JOYRM.md",
            "../LICENSE",
            "../NOTICE",
            "results/judge.json",
        )
    ]
    if digest(docs[-1]) != digest(ROOT / "report.json"):
        raise ValueError("stale report")
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        for label in LABELS:
            out = folder / label
            out.mkdir()
            src = ROOT / label
            for path in src.glob("*.e2ew"):
                (out / path.name).symlink_to(path.resolve())
            summary = json.loads((src / "summary.json").read_text())
            if label == "judge":
                cfg = summary["config"]
                cfg["scorer"] = portable(cfg["scorer"])
            (out / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n"
            )
        prism_package.bundle(
            root=ROOT,
            model_root=folder,
            dev=DEV,
            labels=LABELS,
            runner=run,
            name="Judge",
            files=[
                *docs,
                ROOT / "choices.html",
                ROOT / "rewards.html",
                ROOT / "JoyRM-1.zip",
            ],
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, ROOT / "judge")
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("command", choices=["menus", "report", "package"])
        {"menus": menus, "report": report, "package": package}[
            cli.parse_args().command
        ]()
