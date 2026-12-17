"""Replay every autonomous run and show complete training menus."""

import json

from accord_review import mark
from cascade_review import generate
from orbit_trial import DEV, POLICIES, ROOT, actors
from pulse_reward import measure, norm_styles, raw_styles
from pulse_trace import account
from reprise_review import annotate
from reprise_reward import Reprise
from v9_collect import digest


def explain(r, g, role):
    """Apply both returns to one observed run without claiming counterfactual play."""
    annotate(r, g, role)
    rule = Reprise(role)
    won = int(g["won"])
    terminal = 0.2 * won + 0.8 * rule.target(g)
    if (
        abs(
            terminal
            - (0.2 * won + 0.4 * max(r["score"], r["engine"]) + 0.4 * r["reprise"])
        )
        > 1e-5
    ):
        raise ValueError("inconsistent return")
    detail = {
        "win": won,
        "terminal": round(terminal, 5),
        "cut": rule.base.reference["cut"],
    }
    if won:
        detail["axes"] = norm_styles(
            raw_styles(measure(g)), rule.base.reference["knots"]
        )
        detail["coverage"] = []
        for k in sorted(g["bosses"], key=int):
            a = account(g["bosses"][k])
            detail["coverage"].append([a["traced"], a["total"]])
    r["explanation"] = detail


def stored(report):
    path = ROOT / "screens.json"
    if digest(path) != report["evidence"]["screens"]:
        raise ValueError("different training menus")
    return json.loads(path.read_text())


if __name__ == "__main__":
    generate(
        ROOT / "report.json",
        root=ROOT,
        labels=POLICIES,
        starts=DEV,
        actor_fn=actors,
        arm="orbit",
        menu_fn=stored,
        mark=mark,
        extra=explain,
    )
