"""Release a paired policy trial and reproducible terminal receipts."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import chord_fit
import horizon_choices
import judge_audit
import judge_fit
import judge_trial
import loom_views
import prism_package
import prism_report
import proof_audit
import proof_trial
import recur_audit
import recur_trial
from axis_rollout import OPENINGS
from duet_play import main
from horizon_report import public_training
from joyrm import RewardModel
from joyrm.realized import RealizedRewardModel
from joyrm.reuse import ReuseRewardModel
from pulse_reward import Pulse
from v9_collect import digest
from weave_checks import context


def version(tag):
    if tag == "canopy":
        import canopy_audit
        import canopy_trial

        return canopy_trial, canopy_audit, ReuseRewardModel, 3
    if tag == "recur":
        return recur_trial, recur_audit, ReuseRewardModel, 3
    if tag == "proof":
        return proof_trial, proof_audit, RealizedRewardModel, 2
    if tag == "judge":
        return judge_trial, judge_audit, RewardModel, 1
    raise ValueError("unknown trial")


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


def run(folder, role, opening, *, full=False, tag="judge"):
    _, _, backend, number = version(tag)
    LABELS = (tag, "binary")
    g = loom_views.run(folder, role, opening, full=True, allowed=LABELS)
    if full:
        return g
    meta = json.loads((folder / "summary.json").read_text())
    if meta["label"] == tag:
        paths = ["joyrm/model.json", "joyrm/__init__.py", "v9_score.py"]
        if number >= 2:
            paths.append("joyrm/realized.py")
        if number == 3:
            paths.extend(["joyrm/evidence.py", "joyrm/reuse.py"])
        for p in paths:
            if (
                digest(Path(__file__).parent / p)
                != portable(meta["config"]["scorer"])[p]
            ):
                raise ValueError("scorer changed")
    receipt = backend().evaluate(g)
    pulse = Pulse(role)
    return {
        "policy": meta["label"],
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "proxy_high": pulse.target(g) >= pulse.reference["cut"],
        "joyrm": receipt,
        "terminal_reward": receipt["reward"] if meta["label"] == tag else int(g["won"]),
    }


def menus(tag="judge"):
    trial = version(tag)[0]
    LABELS = (tag, "binary")
    horizon_choices.generate(root=trial.ROOT, policies=trial.files, labels=trial.NAMES)
    for label in LABELS:
        result = context(label, get_weights=trial.weights)
        (trial.ROOT / f"context-{label}.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )


def report(tag="judge"):
    trial, audit, _, number = version(tag)
    ROOT, DEV, POLICIES = trial.ROOT, trial.DEV, trial.POLICIES
    LABELS = (tag, "binary")
    fields = ("build_win", "combat_win", "joy_win", "payout")
    if number >= 2:
        fields += ("realized_win", "marked")
    if number == 3:
        fields += recur_audit.FIELDS

    def checked(k):
        if tag == "canopy":
            from canopy_fit import validate

            return validate(k)
        if k in ("judge", "proof", "recur"):
            return judge_fit.validate(k)
        return chord_fit.validate(k)

    d = prism_report.report(
        root=ROOT,
        dev=DEV,
        tag=tag,
        labels=LABELS if tag == "canopy" else POLICIES[1:],
        policies_to_run=POLICIES,
        validated=checked,
        check=trial.verify,
        menu_files=trial.files,
        observe=audit.observe,
        fields=fields,
        source_panel=OPENINGS,
        extra_comparisons=((tag, POLICIES[-2]),),
    )
    if any(
        x["training"] != d["training"]["binary"]["training"]
        for x in d["training"].values()
    ):
        raise ValueError("different training samples")
    d["training"] = public_training(d["training"])
    for entry in d["training"].values():
        cfg = entry["config"]
        if "scorer" in cfg:
            cfg["scorer"] = portable(cfg["scorer"])
    if tag == "canopy":
        from canopy_data import HOLD
        from canopy_rewards import TABLE

        d["expanded"] = json.loads((ROOT / "check.json").read_text())
        if d["expanded"]["source"] != digest(Path(audit.__file__)) or d["expanded"][
            "held_sha256"
        ] != digest(HOLD):
            raise ValueError("stale continuation audit")
        d["joint_wins"] = audit.common()
        d["fit_coverage"] = json.loads(TABLE.read_text())["counts"]
    else:
        d["held_reward_check"] = audit.held()
        if number >= 2:
            d["fit_coverage"] = json.loads((ROOT / "fit_coverage.json").read_text())
    if number >= 2:
        d["audit_sha256"] = {
            k: digest(Path(k))
            for k in ("joyrm/evidence.py", "proof_audit.py", "judge_audit.py")
        }
    if number == 3:
        for k in ("recur_audit.py", "joyrm/review.py"):
            d["audit_sha256"][k] = digest(Path(k))
    if tag == "canopy":
        d["audit_sha256"]["joyrm/guard.py"] = digest(Path("joyrm/guard.py"))
        d["audit_sha256"]["joyrm/revisit.py"] = digest(Path("joyrm/revisit.py"))
        if d["expanded"]["delayed_probe"] != d["audit_sha256"]["joyrm/revisit.py"]:
            raise ValueError("changed delayed use test")
    d["context"] = {}
    for label in LABELS:
        x = json.loads((ROOT / f"context-{label}.json").read_text())
        if x["actor"] != d["actors"][label][-1]:
            raise ValueError("context mismatch")
        d["context"][label] = x
    (ROOT / "report.json").write_text(
        json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def package(tag="judge"):
    trial, _, _, number = version(tag)
    ROOT, DEV = trial.ROOT, trial.DEV
    LABELS = (tag, "binary")
    docs = [
        Path(s)
        for s in (
            f"{tag.upper()}.md",
            *(["JOYRM3.md"] if number == 3 else []),
            *(["JOYRM2.md"] if number >= 2 else []),
            "JOYRM.md",
            "../LICENSE",
            "../NOTICE",
            *(["results/recur_common.json"] if tag == "recur" else []),
            f"results/{tag}.json",
        )
    ]
    if digest(docs[-1]) != digest(ROOT / "report.json"):
        raise ValueError("stale report")
    if tag == "recur" and json.loads(docs[-2].read_text())["primary_sha256"] != digest(
        docs[-1]
    ):
        raise ValueError("stale paired analysis")
    scorer = ROOT / (
        f"JoyRM-{number}.pyz" if tag == "canopy" else f"JoyRM-{number}.zip"
    )
    if (
        tag == "canopy"
        and digest(scorer)
        != json.loads(docs[-1].read_text())["training"][tag]["config"]["distribution"]
    ):
        raise ValueError("wrong reward package")
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        for label in LABELS:
            out = folder / label
            out.mkdir()
            src = ROOT / label
            for path in src.glob("*.e2ew"):
                (out / path.name).symlink_to(path.resolve())
            summary = json.loads((src / "summary.json").read_text())
            if label == tag:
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
            runner=partial(run, tag=tag),
            name=tag.capitalize(),
            files=[
                *docs,
                ROOT / "choices.html",
                ROOT / "rewards.html",
                *([ROOT / "forks.html"] if number == 3 else []),
                scorer,
                *([recur_trial.ROOT / "JoyRM-3.zip"] if tag == "canopy" else []),
            ],
        )


def cli_main(tag="judge"):
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(partial(run, tag=tag), version(tag)[0].ROOT / tag)
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("command", choices=["menus", "report", "package"])
        {"menus": menus, "report": report, "package": package}[
            cli.parse_args().command
        ](tag)


if __name__ == "__main__":
    cli_main()
