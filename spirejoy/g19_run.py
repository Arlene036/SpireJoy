"""Fixed, unseen A10 openings. All arms are offline and greedy."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g15_collect import ROOT, weights
from g15_run import BIN, check
from g18_collect import ROLES, TRAIN, digest, read, write
from g18_collect import TEST as OLD
from g18_fit import model, validated

OUT = Path("runs/g19")
TEST = list(range(109303000, 109303500)) + list(range(109901000, 109901500))
EXTRA = TEST[:64] + TEST[500:564]
MAIN = ("guide", "standard", "win")
ACTORS = {
    "guide": "g19_guide",
    "standard": model("guide"),
    "win": model("win"),
    "scale": "g19_scale",
    "reliable": "g19_reliable",
    "off": "g19_guide",
}
PAIRS = [
    ("guide", "win"),
    ("guide", "standard"),
    ("standard", "win"),
    ("guide", "off"),
    ("scale", "standard"),
    ("reliable", "standard"),
    ("guide", "scale"),
    ("guide", "reliable"),
    ("off", "standard"),
]
FOLDER = OUT / "test"


def design():
    if len(set(TEST)) != 1000 or set(TEST) & set(TRAIN + OLD):
        raise ValueError("duplicate opening")
    return {
        "main": list(MAIN),
        "arms": ACTORS,
        "test": TEST,
        "extra": EXTRA,
        "pairs": list(map(list, PAIRS)),
        "runner": digest(Path(__file__)),
        "play": digest(BIN),
        "fit": digest(Path("g18_fit.py")),
        "mode": "greedy",
    }


def relation(k):
    if k in ("standard", "win"):
        return validated("guide" if k == "standard" else k)
    from g19_fit import validated as fitted

    if k == "off":
        return {**fitted("guide"), "lambda": 0.0, "scale": 0.0, "gain": 0.0}
    return fitted(k)


def prepare(k):
    path = FOLDER / k
    path.mkdir(parents=True, exist_ok=True)
    write(path / "relation.json", relation(k))
    write(
        path / "lock.json",
        {
            "actor": digest(ROOT / ACTORS[k] / "summary.json"),
            "panel": digest(OUT / "evaluation.json"),
            "relation": digest(path / "relation.json"),
        },
    )
    return path


def play(job):
    k, h, s = job
    dest = FOLDER / k / f"{h}-{s}.gz"
    rel = dest.parent / "relation.json"
    spec = json.loads(rel.read_text())
    if dest.is_file():
        (g,) = read(dest)
        check(g, spec)
        return
    a, c, d = weights(ACTORS[k])
    raw = subprocess.check_output(
        [BIN, a, c, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(rel), VECLIB_MAXIMUM_THREADS="1"),
    )
    g = json.loads(raw)
    check(g, spec)
    tmp = dest.with_suffix(".pending")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(dest)
    print(k, h, s, int(g["won"]), flush=True)


def run(jobs, keys, small):
    if not set(keys) <= set(ACTORS) or len(set(keys)) != len(keys):
        raise ValueError("invalid arm")
    write(OUT / "evaluation.json", design())
    for k in keys:
        prepare(k)
    with ThreadPoolExecutor(jobs) as pool:
        for block in (EXTRA, [] if small else [s for s in TEST if s not in EXTRA]):
            tasks = [
                (k, h, s)
                for s in block
                for h in ROLES
                for k in keys
                if k in MAIN or s in EXTRA
            ]
            list(pool.map(play, tasks))


if __name__ == "__main__":
    keys = [s for s in sys.argv[2:] if not s.startswith("--")]
    run(int(sys.argv[1]), keys or list(ACTORS), "--small" in sys.argv)
