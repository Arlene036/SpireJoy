"""Reproduce the Graph 24 guide optimizer, substituting one ranking target."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g24_batches
import g24_fit as prior
from g17_towers import group
from g21_collect import BASE, ROOT, actor_files, digest, lock_actor, write
from g25_credit import targets
from g25_run import ACTORS, OUT

LABEL = ACTORS["credit"]
FOLDER = ROOT / LABEL
RESULT = Path("results/graph25-credit.json")


def metadata():
    return {
        "actor": LABEL,
        "parent": lock_actor(BASE),
        "control": prior.metadata("guide"),
        "plan": digest(Path("GRAPH25_PLAN.md")),
        "trainer": digest(Path(__file__)),
        "target": digest(Path("g25_credit.py")),
        "actors": [digest(f) for f in actor_files(FOLDER)],
        "state": digest(FOLDER / "joint.pt"),
        "relation": digest(FOLDER / "relation.json"),
    }


def validate():
    cfg = prior.validate("guide")
    meta = metadata()
    report = json.loads(RESULT.read_text())
    if (
        json.loads((FOLDER / "summary.json").read_text()) != meta
        or report["meta"] != meta
        or len(report["steps"]) != prior.optimizer.STEPS + 1
        or json.loads((FOLDER / "relation.json").read_text()) != cfg
        or not report["checks"]
        or not all(report["checks"].values())
    ):
        raise ValueError("unmatched credit fit")
    return cfg


def export(key, net, state, info):
    import torch

    if key != "guide":
        raise ValueError("unmatched training arm")
    reference = json.loads(Path("results/graph24-guide.json").read_text())
    # No change to the trajectories, PPO reward, towers, action masks or rows.
    checks = {
        "counts": info["observations"] == reference["observations"],
        "follow": info["comparisons"]["follow"] == reference["comparisons"]["follow"],
        "root_wins": all(
            x[0] == y[0]
            for x, y in zip(
                info["comparisons"]["root"]["contrast_mass"],
                reference["comparisons"]["root"]["contrast_mass"],
                strict=True,
            )
        ),
        "initial": info["steps"][0]["values"] == reference["steps"][0]["values"],
        "changed_gradient": info["grad"] != reference["grad"],
    }
    changed = Counter(
        group(n)
        for n, x in net.state_dict().items()
        if not torch.equal(x, state["model"][n])
    )
    if set(changed) != {"build", "combat"} or not all(checks.values()):
        raise ValueError((checks, changed, info["steps"][0]))
    FOLDER.mkdir(exist_ok=True)
    for i, f in enumerate(actor_files(FOLDER)):
        net.export(f, i == 1, LABEL, draft=i == 2)
    torch.save({**state, "model": net.state_dict()}, FOLDER / "joint.pt")
    write(FOLDER / "relation.json", prior.validate("guide"))
    meta = metadata()
    write(FOLDER / "summary.json", meta)
    write(RESULT, {"meta": meta, "changes": changed, "checks": checks, **info})


def main():
    import torch

    torch.set_num_threads(2)
    prior.validate("guide")
    prior.validate("win")
    if not RESULT.exists():
        with (
            patch.object(g24_batches, "targets", targets),
            patch.multiple(prior, OUT=OUT, save=export),
        ):
            prior.fit("guide")
    validate()


if __name__ == "__main__":
    main()
