"""Self-contained local A10 package with policies, frozen scorer and verified replays."""

import json
from pathlib import Path
from shutil import copyfile

from g10_release import archive
from g16_overlap import PACKAGE
from g19_run import BIN
from g22_reward import SCORES
from g24_data import RESULT, validate
from g24_run import (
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
    """First qualifying guide win per hero in the ordered test panel, with matched controls."""
    from g14_cycle import cycle
    from g21_collect import read, write
    from g21_observe import observe
    from g22_examples import Pulse, deck, inspect, mesh_observe, strip, thin

    snapshots = {}
    for hero in ROLES:
        pulse = Pulse(hero)
        for opening in TEST:
            (g,) = read(FOLDER / "guide" / f"{hero}-{opening}.gz")
            if not g["won"]:
                continue
            if hero == "Ironclad":
                match = any(
                    cycle(b).get("replay_after_compression")
                    for b in g["bosses"].values()
                )
            else:
                match = any(observe(b).get("effective") for b in g["bosses"].values())
            if match:
                break
        else:
            raise ValueError("no qualifying held-out examples")
        snapshot = {"opening": opening, "cut": pulse.reference["cut"]}
        snapshots[hero] = snapshot
        for k in MAIN:
            (g,) = read(FOLDER / k / f"{hero}-{opening}.gz")
            g.pop("kg")
            item = snapshot[k] = {
                "won": g["won"],
                "size": len(g["deck"]),
                "cards": deck(g["deck"]),
            }
            if g["won"]:
                item.update(
                    pulse=pulse.target(thin(mesh_observe.strip(strip(g)))),
                    joy=Joy17RewardModel().evaluate(g)["joy"],
                    fights=[inspect(b) for b in g["bosses"].values()],
                )
    write(OUT / "plays.json", snapshots)


def package():
    validate()
    report = json.loads(Path("results/graph24.json").read_text())
    parity = json.loads(Path("results/graph24-parity.json").read_text())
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
    copyfile("GRAPH24_PLAN.md", OUT / "GRAPH24_PLAN.md")
    copyfile("GRAPH24_METHOD.md", OUT / "GRAPH24_METHOD.md")
    (OUT / "payout.py").write_text(
        Path("g22_payout.py")
        .read_text()
        .replace("graph22-calibration.json", "graph24-calibration.json")
        .replace("three training rewards", "training utilities and raw rule score")
        .replace(
            '"standard": r,',
            '"raw_rule": r,\n        "random": w * (floor + (1 - floor) * f**4),\n        "broad": w * (floor + (1 - floor) * f**4),',
        )
    )
    replay_examples()
    copyfile(SCORES, Path("results/graph24-calibration.json"))
    archive(
        OUT / "SpireToy-Graph24.zip",
        24,
        OUT,
        EXTRA,
        {k: FOLDER / k for k in models},
        models,
        executable=BIN,
        reviews=(
            "GRAPH24_METHOD.md",
            "GRAPH24_PLAN.md",
            "payout.py",
            "examples.json",
            "planner.json",
            "plays.json",
        ),
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
