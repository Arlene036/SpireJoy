"""Self-contained local A10 package with policies, frozen scorer and verified replays."""

import json
from pathlib import Path
from shutil import copyfile

from g10_release import archive
from g16_overlap import PACKAGE
from g19_run import BIN
from g22_reward import SCORES
from g23_data import RESULT, validate
from g23_run import (
    ACTORS,
    EXTRA,
    FOLDER,
    MAIN,
    OUT,
    ROLES,
    TEST,
    design,
    digest,
    prepare,
    relation,
)
from joyrm.joy17 import Joy17RewardModel


def replay_examples():
    """Two post-evaluation illustrations. None of these inputs enter the fit."""
    from g21_collect import read, write
    from g22_examples import Pulse, deck, inspect, mesh_observe, strip, thin

    result = {}
    for hero, opening in (("Ironclad", 113303289), ("Silent", 113303129)):
        if opening not in TEST:
            raise ValueError("example outside evaluation")
        pulse = Pulse(hero)
        snapshot = {"opening": opening, "cut": pulse.reference["cut"]}
        result[hero] = snapshot
        for k in MAIN:
            (g,) = read(FOLDER / k / f"{hero}-{opening}.gz")
            if not g["won"]:
                raise ValueError("expected common win")
            g.pop("kg")
            snapshot[k] = {
                "cards": deck(g["deck"]),
                "size": len(g["deck"]),
                "pulse": pulse.target(thin(mesh_observe.strip(strip(g)))),
                "joy": Joy17RewardModel().evaluate(g)["joy"],
                "fights": [inspect(b) for b in g["bosses"].values()],
            }
    a, b = (result[h]["guide"]["fights"] for h in ("Ironclad", "Silent"))
    if not (
        any(
            f["cycle"].get("replay_after_compression")
            and sum(bool(y["draws_between"]) for y in f["repeated_hits"]) >= 2
            for f in a
        )
        and sum(f["turn_counts"].get("effective", 0) for f in b) == 2
    ):
        raise ValueError("missing combat evidence")
    write(OUT / "plays.json", result)


def package():
    validate()
    report = json.loads(Path("results/graph23.json").read_text())
    parity = json.loads(Path("results/graph23-parity.json").read_text())
    training = json.loads(RESULT.read_text())
    locks = {k: prepare(k) for k in ACTORS}
    if (
        report["subset_only"]
        or report["design"] != design()
        or report["locks"] != locks
        or not report["reward"] == training["source"]["reward"] == digest(PACKAGE)
        or report["calibration"] != digest(SCORES)
        or not set(parity) == set(ACTORS) == set(report["cells"])
    ):
        raise ValueError("stale model or evaluation")
    for k, cells in report["cells"].items():
        if set(parity[k]) != set(ROLES) or any(
            cells[h]["runs"] != len(TEST if k in MAIN else EXTRA) for h in ROLES
        ):
            raise ValueError("incomplete evaluation")
    examples = json.loads((OUT / "examples.json").read_text())
    if examples["locks"] != {k: locks[k] for k in MAIN}:
        raise ValueError("stale examples")
    models = {
        k: {"actor": actor, "relation": relation(k), "engine": BIN.name}
        for k, actor in ACTORS.items()
    }
    copyfile("GRAPH23_PLAN.md", OUT / "GRAPH23_PLAN.md")
    copyfile("GRAPH23_METHOD.md", OUT / "GRAPH23_METHOD.md")
    (OUT / "payout.py").write_text(
        Path("g22_payout.py")
        .read_text()
        .replace("graph22-calibration.json", "graph23-calibration.json")
        .replace("three training rewards", "training utilities and raw rule score")
        .replace(
            '"standard": r,',
            '"raw_rule": r,\n        "joint": w * (floor + (1 - floor) * f**4),',
        )
    )
    replay_examples()
    copyfile(SCORES, Path("results/graph23-calibration.json"))
    archive(
        OUT / "SpireToy-Graph23.zip",
        23,
        OUT,
        EXTRA,
        {k: FOLDER / k for k in models},
        models,
        executable=BIN,
        reviews=(
            "GRAPH23_METHOD.md",
            "GRAPH23_PLAN.md",
            "payout.py",
            "examples.json",
            "plays.json",
            "planner.json",
        ),
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
