"""Check parity and isolate graph sensitivity at fixed drafts and combat hands."""

from pathlib import Path
from unittest.mock import patch

import torch

import g91_audit as ref
import g94_audit as prev
from g26_eval import HEROES, encode
from g89_audit import panel
from g96_play import ARMS, KEYS, STUDENTS, folder, home, settings, stamp
from v8_collect import digest


def menu(h):
    rows = panel(h)
    return {
        "draft": ref.draft(rows),
        "tracking": {k: prev.tracking(rows, k) for k in STUDENTS},
        "combat": ref.combat(ref.load_hands(h)),
        "continuation": prev.continuation(rows),
    }


def main():
    torch.set_num_threads(1)
    with (
        patch.multiple(
            prev,
            ARMS=ARMS,
            KEYS=KEYS,
            folder=folder,
            home=home,
            settings=settings,
            stamp=stamp,
            PROBE=range(236100000, 236100006),
        ),
        patch.multiple(ref, actor=prev.actor, KEYS=KEYS),
    ):
        result = {
            "source": digest(Path(__file__)),
            "dependencies": {
                str(f): digest(f)
                for f in [
                    Path("g94_audit.py"),
                    Path("g91_audit.py"),
                    ref.PANEL_FILE,
                    ref.PANEL,
                ]
            },
            "parity": {k: prev.validate(k) for k in ARMS},
            "heroes": {h: menu(h) for h in HEROES},
        }
    Path("results/graph96-audit.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
