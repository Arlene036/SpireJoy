"""Check transfer on an earlier, independently generated Act 2 boss action bank."""

from pathlib import Path
from unittest.mock import patch

import g122_transfer as previous
import g123_play
from g26_eval import encode
from g123_entries import load
from v8_collect import digest

OUT = Path("results/graph123-late.json")
ACTORS = ("parent", "sequence", "combat_only", "bare", "warm", "historical")


def report():
    seen = {r["opening"] for p in ("train", "hold") for r in load(p)}
    if seen.intersection(t["opening"] for t, _, _, _ in previous.read()):
        raise ValueError("overlapping runs")
    with patch.multiple(previous, suite=g123_play, ARMS=ACTORS):
        return {**previous.report(), "adapter": digest(Path(__file__))}


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
