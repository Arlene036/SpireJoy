"""Independent full A10 runs. Only card rewards are exposed to the adapter."""

import json
import os
import random
import subprocess
import threading
from concurrent import futures
from hashlib import sha256
from pathlib import Path

CHARS = ("Ironclad", "Silent")
TEST = tuple(random.Random(1729).sample(range(200000, 900000), 20))
TRAIN = range(30000, 30032)
ONLINE = range(41000, 41024)
THREAD = threading.local()
NET_HASH = "7a120410a90221e0889a787ece486af4aff3b87907b2fb5b7eade9ad14779a29"


def play(task):
    char, seed, mode, policy, stamp = task
    path = Path(f"runs/{mode}/{char}-{seed}.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        d = json.loads(path.read_text())
        if d.get("stamp", "") != stamp:
            raise ValueError(f"Stale cache {path}")
        return d
    if not hasattr(THREAD, "env"):
        THREAD.env = subprocess.Popen(
            ["target/release/spirejoy"], stdin=-1, stdout=-1, text=True
        )
    p = THREAD.env

    def send(x):
        print(x, file=p.stdin, flush=True)

    rng = random.Random(seed)
    send(f"{char} {seed}")
    picks = []
    while True:
        d = json.loads(p.stdout.readline())
        if "outcome" in d:
            break
        k = d["teacher"]
        if mode == "explore" and rng.random() < 0.25:
            k = rng.choice(
                sorted(
                    range(len(d["logits"])), key=d["logits"].__getitem__, reverse=True
                )[:2]
            )
        if policy is not None:
            k = policy(char, d, rng)
        d["selected"] = k
        picks.append(d)
        send(k)
    if d["outcome"] not in ("won", "lost"):
        raise RuntimeError((char, seed, d["error"]))
    d.update(char=char, seed=seed, mode=mode, picks=picks, stamp=stamp)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, separators=(",", ":")))
    tmp.replace(path)
    print(mode, char, seed, d["outcome"], flush=True)
    return d


def batch(seeds, policies):
    if sha256(Path("net.e2ew").read_bytes()).hexdigest() != NET_HASH:
        raise ValueError("Wrong allchar weights")
    tasks = [
        (c, s, m, f, stamp)
        for s in seeds
        for c in CHARS
        for m, (f, stamp) in policies.items()
    ]
    with futures.ThreadPoolExecutor(int(os.getenv("JOBS", "6"))) as pool:
        return list(pool.map(play, tasks))


if __name__ == "__main__":
    batch(TEST, {"teacher": (None, "")})
