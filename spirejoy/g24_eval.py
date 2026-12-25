"""Reuse the exact Graph 22 estimands, with all files scoped to the new run."""

import sys
from pathlib import Path
from unittest.mock import patch

import g22_eval as prior
from g24_run import EXTRA, MAIN, TEST, config


def main(mode):
    dest = Path("results/graph24.json")
    cfg = config()

    def save(path, value):
        if path != dest and not path.name.startswith("graph22-"):
            raise ValueError("unrecognized result")
        from g21_collect import write

        write(path.with_name(path.name.replace("graph22-", "graph24-")), value)

    with patch.multiple(prior, **cfg, DEST=dest, write=save):
        if mode == "evidence":
            prior.check()
            for run, keys, switches, edition in (
                (TEST, MAIN, (), "24"),
                (
                    EXTRA,
                    tuple(cfg["ACTORS"]),
                    (("guide", "off"), ("heavy", "off")),
                    "24-subset",
                ),
            ):
                prior.evidence(
                    arms=keys,
                    panel=run,
                    folder=cfg["FOLDER"],
                    switches=switches,
                    relation=cfg["relation"],
                    edition=edition,
                )
        elif mode == "parity":
            prior.parity()
        elif mode == "observe":
            prior.observations()
        elif mode in ("main", "small"):
            prior.report(mode == "small")
        else:
            raise ValueError(mode)


if __name__ == "__main__":
    for mode in sys.argv[1:] or ("main", "observe", "parity", "evidence"):
        main(mode)
