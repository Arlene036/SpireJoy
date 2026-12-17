"""Score both disjoint validation panels together with paired intervals."""

import json

from v9_collect import ACTOR, PANEL, PARENT, ROLES, digest
from v9_eval import report
from v91_run import local_panel
from v95_repeat import DEST, NEW, check_panel
from v96_repeat import existing
from v98_run import CONTROL, MODEL, OUT, REFERENCE


def run(out=OUT, control=CONTROL, model=MODEL, anchor="V9.7", name="V9.8"):
    check_panel()
    if set(NEW).intersection(PANEL) or len({name, anchor, "V8-B"}) != 3:
        raise ValueError("duplicate starts or policies")
    inputs = {
        "V8-B": (PARENT, REFERENCE / "reference/V8-B", DEST / "V8-B"),
        anchor: (control, control.parent / "eval", control.parent / "repeat" / anchor),
        name: (model, out / "eval", out / "repeat" / name),
    }
    paths = {}
    for label, (checkpoint, first, second) in inputs.items():
        if json.loads((first / "config.json").read_text())[1] != digest(ACTOR):
            raise ValueError("changed simulator")
        paths[label] = local_panel(checkpoint, first) + existing(second, checkpoint)
    result = report(paths, out / "pooled", anchor=anchor)
    for role in ROLES:
        for label, row in result[role]["policies"].items():
            if row["runs"] != len(NEW) + len(PANEL):
                raise ValueError("missing starts")
            print(
                role,
                label,
                result[role]["community_gap"][label]["weighted_pp"],
                row["wins"],
                row["S_win"],
                row["win_boss_means"],
                row.get("delta_vs_parent_95"),
                row["common_delta_S"],
                row["common_wins"],
                row["common_delta_size"],
            )
        print(role, result[role]["community_gap"]["coverage"])


if __name__ == "__main__":
    run()
