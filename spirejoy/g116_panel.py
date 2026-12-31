"""Paired Act 2 resets, kept separate from natural runs."""

from pathlib import Path

from g26_eval import HEROES, encode
from g112_entries import REPS
from g112_panel import panel
from g116_play import BASE, HOLD, PAIRS, held
from v8_collect import digest


def report():
    data = {k: held(k) for k in HOLD}
    return {
        "source": digest(Path(__file__)),
        "files": {k: digest(BASE / f"hold-{k}.json") for k in HOLD},
        "hold": {
            h: panel(
                {k: [r for r in arr if r["hero"] == h] for k, arr in data.items()},
                REPS["hold"],
                PAIRS,
            )
            for h in HEROES
        },
    }


if __name__ == "__main__":
    Path("results/graph116-entries.json").write_text(encode(report()) + "\n")
