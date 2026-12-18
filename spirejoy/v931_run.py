"""Joint PPO and all-outcome ranking with a connected-turn reward."""

import json
import math

from v9_collect import ROLES, ROOT
from v915_run import run, verify
from v921_run import write
from v922_run import compare
from v923_run import validation
from v927_blend import measure as common
from v928_eight import prepare_eight
from v929_run import NAME as ANCHOR
from v929_run import OUT as PREV
from v929_run import PREV as BASE
from v929_run import matched as verify_control
from v931_chain import OUT, measure
from v931_profile import preflight, verify_profile

NAME = "V9.31"


def matched(a, b):
    compare(
        a,
        b,
        modes=("mean_blend", "mean_chain"),
        selectors=("weighted_pairs", "weighted_pairs"),
    )
    report = json.loads((OUT / "weights.json").read_text())
    if (
        any(
            x.get("joint_win_rank")
            or not x["weighted_rank"]
            or x["ranking_repeats"] != 8
            for x in (a, b)
        )
        or a["rank_grid_sha256"] != report["control_sha256"]
        or b["rank_grid_sha256"] != report["rank_grid_sha256"]
    ):
        raise ValueError("unexpected ranking data or treatment")
    stats = report["batches"][b["batch"]]
    if b["ranking"]["pairs"] != sum(x["weighted_pairs"] for x in stats.values()) or b[
        "pairs_A"
    ] != sum(x["weighted_pairs"] for x in report["batches"]["A"].values()):
        raise ValueError("changed ranking counts")
    if b["ranking"]["ranked"] != sum(x["weighted_menus"] for x in stats.values()):
        raise ValueError("changed ranked menu count")
    for role, row in stats.items():
        if not math.isclose(
            b["ranking"][role + "_rank_mass"], row["mass"], abs_tol=1e-10
        ):
            raise ValueError("changed ranking weights")
    if b["epoch"] == 1 and math.isclose(
        a["ppo"]["mse_J"], b["ppo"]["mse_J"], abs_tol=1e-10
    ):
        raise ValueError("unchanged initial joint targets")


def check_previous():
    if not (PREV / "blend.complete").is_file():
        raise ValueError("missing weighted all-outcome control")
    verify(PREV, verify_control, BASE)
    verify_profile(
        json.loads((OUT / "profile.json").read_text()),
        json.loads((OUT / "weights.json").read_text()),
    )


def finish(out, *, name=NAME, anchor=ANCHOR, prev=PREV, check=matched):
    training = preflight(*prepare_eight(output=out, boss_pool="mean_chain"))
    verify(out, check, prev)
    summary = json.loads((OUT / "profile.json").read_text())
    verify_profile(summary, training)
    checkpoints = [
        json.loads((out / x / "summary.json").read_text()) for x in ("epoch1", "epoch2")
    ]
    for role in ROLES:
        actual = sum(x["training"][role + "_J"] for x in checkpoints)
        if not math.isclose(
            actual, summary[role]["parents"]["score_chain_sum"], abs_tol=1e-9
        ):
            raise ValueError("parent PPO targets disagree")
    evaluate_scores(out, name, anchor, prev, training)


def evaluate_scores(out, name, anchor, prev, training, *, extra=None):
    """Keep the two fixed scales, optionally reporting a new treatment as well."""
    table = json.loads((ROOT / "calibration.json").read_text())

    def evaluate(observe, keys):
        return validation(
            out,
            table,
            name=name,
            anchor=anchor,
            prev=prev,
            ref_file="blend.json",
            observe=observe,
            keys=keys,
        )

    common_scores = evaluate(common, ("curve", "blend"))
    chain_scores = evaluate(measure, ("blend", "chain"))
    if extra is not None:
        key, observe = extra
        expanded = validation(
            out,
            table,
            name=name,
            anchor=anchor,
            prev=prev,
            ref_file="chain.json",
            observe=observe,
            keys=("chain", key),
        )
        for role in ROLES:
            for label, values in chain_scores[role]["policies"].items():
                if not math.isclose(
                    values["score_chain_sum"],
                    expanded[role]["policies"][label]["score_chain_sum"],
                    abs_tol=1e-10,
                ):
                    raise ValueError("changed chain scores")
        write(out / f"{key}.json", {"evaluation": expanded})
    for role in ROLES:
        for label, values in common_scores[role]["policies"].items():
            if not math.isclose(
                values["score_blend_sum"],
                chain_scores[role]["policies"][label]["score_blend_sum"],
                abs_tol=1e-10,
            ):
                raise ValueError("common evaluation changed")
    write(out / "chain.json", {"evaluation": chain_scores})
    write(out / "blend.json", {"training": training, "evaluation": common_scores})
    (out / "blend.complete").write_text("ok\n")


if __name__ == "__main__":
    run(
        OUT,
        NAME,
        matched,
        boss_pool="mean_chain",
        previous=(PREV, ANCHOR, "mean_blend", check_previous),
        eight_repeats=True,
        weighted_rank=True,
        eval_jobs=2,
        finalize=finish,
    )
