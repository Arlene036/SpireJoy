"""Separate the fixed-scale contrast from the opening-coverage contrast."""

import json

from duet_report import assemble, interaction
from pivot_fit import validated
from pivot_pace import audit as pace
from pivot_probe import policies
from pivot_repeat import audit as repetition
from pivot_transfer import audit as transfer
from pivot_trial import DEV, FIXED, NEW, POLICIES, ROOT, actors, validate_split
from reprise_drivers import audit
from vector_report import games

PAIRS = [
    *((k, "pivot") for k in POLICIES if k != "pivot"),
    ("duet_win", "duet"),
    ("duet_win", "fixed_win"),
    ("duet", "fixed"),
    ("fixed_win", "fixed"),
    ("fixed_win", "pivot_win"),
    ("duet_win", "pivot_win"),
    ("instinct", "fixed"),
    ("instinct", "duet"),
]


def report():
    validate_split()
    training = {k: validated(k) for k in (*FIXED, *NEW)}
    for key in ("training", "paired", "head"):
        if any(m[key] != training["pivot"][key] for m in training.values()):
            raise ValueError("unpaired training inputs")
    for binary, rules in (FIXED, NEW):
        for k in ("extension", "rank_menus", "rank_options"):
            if training[binary][k] != training[rules][k]:
                raise ValueError("unpaired rank data")
    out, rows, _ = assemble(
        training,
        root=ROOT,
        starts=DEV,
        labels=POLICIES,
        actor_fn=actors,
        fileset=policies(),
        pairs=PAIRS,
    )
    out["interaction"] = {
        k: interaction(rows, (new, new + "_win", old, old + "_win"))
        for k, new, old in (
            ("scale", "fixed", "duet"),
            ("openings", "pivot", "fixed"),
            ("combined", "pivot", "duet"),
        )
    }
    for role, record in out["roles"].items():
        for label, meta in record["policies"].items():
            event = pace(role, games(ROOT / ("eval-" + label), role, DEV))
            if (
                event["wins"] != meta["wins"]
                or event["wins_high"] != meta["proxy_high"]
            ):
                raise ValueError("different denominators")
            meta["pace"] = event
    out["in_sample"] = transfer()
    out["repeats"] = repetition()
    if any(
        q["menus"] != out["probe"]["test"][k]["n"] for k, q in out["repeats"].items()
    ):
        raise ValueError("different numbers of archived menus")
    return out


if __name__ == "__main__":
    path = ROOT / "report.json"
    path.write_text(json.dumps(report(), indent=2, allow_nan=False) + "\n")
    drivers = audit(
        path,
        root=ROOT,
        starts=DEV,
        labels=POLICIES,
        actor_fn=actors,
        control="pivot_win",
    )
    (ROOT / "drivers.json").write_text(
        json.dumps(drivers, indent=2, allow_nan=False) + "\n"
    )
