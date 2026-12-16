"""Fixed panel. Independent of the pilot, online training and fork samples."""

import os
import random
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import arena

SEEDS = random.Random(20261215).sample(range(1100000, 8900000), 1000)
BASE = "frozen1000"


def check():
    assert len(set(SEEDS)) == 1000
    assert not os.getenv("STS2_E2E_GAME_VERSION")
    assert sha256(Path("net.e2ew").read_bytes()).hexdigest() == arena.NET_HASH


if __name__ == "__main__":
    check()

    def one(t):
        c, s = t
        for i in range(3):
            try:
                arena.play((c, s, BASE, None, arena.NET_HASH))
                return
            except (RuntimeError, BrokenPipeError, ValueError) as e:
                print("retry", t, e, flush=True)
                if hasattr(arena.THREAD, "env"):
                    arena.THREAD.env.terminate()
                    del arena.THREAD.env
        raise RuntimeError(t)

    with ThreadPoolExecutor(int(os.getenv("JOBS", "7"))) as pool:
        list(pool.map(one, [(c, s) for s in SEEDS for c in arena.CHARS]))
