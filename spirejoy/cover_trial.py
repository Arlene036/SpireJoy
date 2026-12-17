"""Equal-budget coverage intervention. Compare the four frozen policy cells."""

import json

from pulse_fit import ARMS, EVAL, STARTS, evaluate, train
from pulse_fit import ROOT as RANDOM
from pulse_reward import AXES
from pulse_schedule import ROOT, SELECTED, verify
from v9_collect import ACTOR, ROLES, digest
from video_rules_audit import check_manifest


def evaluator():
    # The original pilot collected its control data before adding the
    # optional replay index. Enforce a single executable for all evaluations.
    expected = check_manifest(RANDOM / "eval-instinct", "eval", EVAL)[0]
    for binary in (ACTOR, ROOT / "eval-v9"):
        if binary.is_file() and digest(binary) == expected:
            return binary
    raise ValueError("missing shared evaluation executable")


def results():
    from cover_audit import add_diagnostics
    from pulse_report import assess, conditional, paired, report

    verify()
    data = report(root=ROOT, sweep=SELECTED)
    old = json.loads((RANDOM / "report.json").read_text())
    if (
        old["knots_sha256"] != data["knots_sha256"]
        or old["eval"]["instinct"] != data["eval"]["instinct"]
    ):
        raise ValueError("references differ")
    for a in ARMS:
        m = check_manifest(RANDOM / ("eval-" + a), "eval", EVAL)
        if m != old["eval"][a] or m[0] != data["eval"][a][0]:
            raise ValueError("inconsistent random evaluation")
        c = data["training"][a]["training"]
        if c["roots_sha256"] != digest(SELECTED / "roots.json") or c[
            "new"
        ] != check_manifest(SELECTED, "sweep", STARTS):
            raise ValueError("changed menus")
        if (
            c["original"] != old["training"][a]["training"]["original"]
            or c["new"][1:] != old["training"][a]["training"]["new"][1:]
        ):
            raise ValueError("mismatched parents")
    data["random_eval_manifest"] = old["eval"]
    for role in ROLES:
        r = data["roles"][role]
        r["effect_of_schedule"] = {}
        for a in ARMS:
            before, meta = assess(role, RANDOM / ("eval-" + a), EVAL)
            after, _ = assess(role, ROOT / ("eval-" + a), EVAL)
            if meta != old["roles"][role]["policies"][a]:
                raise ValueError("old scores changed")
            r["effect_of_schedule"][a] = dict(
                paired(before, after, dimensions=AXES),
                conditional=conditional(before, after),
            )
        if (
            r["sweep"]["distinct_cards"] != r["coverage_audit"]["planned_types"]
            or r["sweep"]["options"] != old["roles"][role]["sweep"]["options"]
        ):
            raise ValueError("coverage does not match schedule")
    add_diagnostics(data)
    return data


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["fit", "report", *ARMS])
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.mode == "fit":
        verify()
        train(sweep=SELECTED, root=ROOT, version="pulse-cover")
    elif args.mode == "report":
        print(json.dumps(results(), indent=2, allow_nan=False))
    else:
        evaluate(args.mode, args.jobs, root=ROOT, actor=evaluator())
