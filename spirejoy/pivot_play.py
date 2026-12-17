"""Replay a local Pivot policy using the matched simulator and score files."""

from functools import partial

from duet_play import main
from duet_play import run as replay
from pivot_trial import FIXED, NEW, ROOT

run = partial(replay, allowed=(*NEW, *FIXED))

if __name__ == "__main__":
    main(run, ROOT / "pivot")
