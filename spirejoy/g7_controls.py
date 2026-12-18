"""Reserve fresh matched starts before opening the data. Keep prior weights fixed."""

from pathlib import Path

from g6_panel import ARMS, PANEL, policy
from g6_run import manifest, run, write
from kg_run import EVAL, ROLES, TRAIN

OUT = Path("runs/g7")
STARTS = list(range(98812000, 98812020)) + list(range(98944000, 98944020))
CONTROLS = ("w", "plain", "internal", "strong")


def locked():
    if set(STARTS).intersection([*TRAIN, *EVAL, *PANEL]) or len(set(STARTS)) != 40:
        raise ValueError("overlap")
    return {
        "controls": {k: manifest(ARMS[k], policy(k), STARTS, False) for k in CONTROLS},
        "roles": list(ROLES),
        "primary": [
            "high_per_start",
            "high_per_win",
            "wins_per_start",
            "with_transfer_per_start",
        ],
        "comparison": "replicate internal vs W and plain. Evaluate a trainable graph residual vs matched controls",
    }


def main():
    write(OUT / "locked.json", locked())
    run([(OUT / k, ARMS[k], policy(k)) for k in CONTROLS], STARTS, False, jobs=11)
    write(OUT / "locked.json", locked())


if __name__ == "__main__":
    main()
