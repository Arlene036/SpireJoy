"""Score the untouched first PPO stage on the same openings as its continuation."""

import sys
from contextlib import contextmanager

import g49_play
from g49_eval import lock, play


@contextmanager
def pretraining():
    # Isolate the alternate source in the single-model playback process.
    key = "pre49"
    parent = g49_play.SOURCE
    if key in g49_play.ARMS:
        raise RuntimeError("nested source override")
    try:
        g49_play.ARMS[key] = (None, "none", False, 1.0, 1.0)
        g49_play.SOURCE = "joy48"
        if g49_play.source(key) != "joy48" or g49_play.policy(key)[0].name != "joy":
            raise ValueError("incorrect PPO checkpoint")
        yield key
    finally:
        g49_play.SOURCE = parent
        del g49_play.ARMS[key]


if __name__ == "__main__":
    with pretraining() as key:
        print(lock(key)["model"]["config"], flush=True)
        play(key, int(sys.argv[1]))
