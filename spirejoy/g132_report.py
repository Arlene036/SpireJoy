"""Produce matched outcome and action tables using the unchanged evaluation protocol."""

from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import json

import g130_report as prev
import g132_factor as factor
import g132_play as play
from g26_eval import encode
from v8_collect import digest

PRIMARY = "aligned"
AUX = (
    "audit",
    "training",
    "events",
    "diagnostics",
    "opportunity",
    "entry",
    "factor",
    "gain",
    "engine",
    "wins",
)


def file(tag=""):
    return Path(f"results/graph132{tag}.json")


def read(tag):
    return json.loads(file(tag).read_text())


def save(tag, doc):
    if not tag:
        doc["code"].update(
            {
                p.name: digest(p)
                for p in sorted(Path().glob("g132_*.py"))
                if p.name != "g132_release.py"
            }
        )
        if doc["primary"] != PRIMARY or set(doc["files"]) != set(play.ARMS):
            raise ValueError("wrong evaluation policy")
        doc["joint_metrics"] = {}
        for key in play.ARMS:
            rows = json.loads((play.BASE / f"{key}-battles.json").read_text())[
                "samples"
            ]
            for h in prev.HEROES:
                data = [r for hero, _, r in rows if h == hero]
                if len(data) != len(play.TEST):
                    raise ValueError("incomplete cohort")
                doc["joint_metrics"].setdefault(h, {})[key] = {
                    k: sum(r.get(k, 0) for r in data)
                    for k in (
                        "second_theme_entered",
                        "second_theme_two_fights",
                        "second_theme_twice",
                        "second_theme_two_wins",
                        "second_energy_twice",
                        "second_energy_two_wins",
                        "all_theme_twice",
                        "all_theme_two_wins",
                        "all_energy_twice",
                        "all_energy_two_wins",
                    )
                }
    p = file(tag)
    p.write_text(encode(doc) + "\n")
    return digest(p)


def main():
    save("-factor", factor.report(read("-entry")))
    with patch.multiple(
        prev,
        play=play,
        PRIMARY=PRIMARY,
        KEYS=("parent", "fixed", *play.CELLS),
        AUX=AUX,
        read=read,
        save=save,
        file=file,
    ):
        prev.main()


if __name__ == "__main__":
    main()
