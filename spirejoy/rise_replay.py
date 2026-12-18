"""Replay complete A10 training trajectories in the simulator, excluding held continuations."""

import gzip
import json
import mmap
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor

import canopy_collect
import chord_extend
import junction_collect
from axis_rollout import OPENINGS
from relay_cache import paths
from rise_capture import BINARY, ROOT
from v9_collect import ROLES, digest, read

CAPTURE = ROOT / "capture"


def actions(path, end):
    # Skip fixed-width token arrays. Read the same index and legal action as v9_data.decode.
    choices = []
    with (
        path.open("rb") as src,
        mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as buf,
    ):
        offset = 0
        for ix in range(end):
            n, k, p, _, _, a, _, index, _ = struct.unpack_from("<9I", buf, offset)
            if index != ix or a >= k or not n or k > 64:
                raise ValueError("invalid replay choice")
            offset += 36 + 486 * n + 7 * k + 6 * p
            if offset > len(buf):
                raise ValueError("short replay")
            choices.append(a)
    return choices


def jobs():
    for r in ROLES:
        for i in OPENINGS:
            yield "natural", paths("binary", r, i)[0][0], 0
    for split, src, n in [
        ("original", junction_collect.OUT, junction_collect.TRAIN_REPS),
        ("extra", chord_extend.OUT, chord_extend.EXTRA),
        ("expanded", canopy_collect.OUT, junction_collect.TRAIN_REPS),
    ]:
        for path in sorted(src.glob("*.gz")):
            yield split, path, 4 * n


def replay(job):
    split, src, n = job
    role, seed = src.stem.split("-")
    out = CAPTURE / split / src.name
    signature = [digest(src), digest(BINARY), n]
    if out.exists():
        if read(out)[0] != signature:
            raise ValueError("changed replay archive")
        return n or 1
    archive = read(src)
    rows = archive[1 : n + 1] if n else [archive[0]]
    if len(rows) != (n or 1):
        raise ValueError("short trajectory archive")
    choices = actions(src.with_suffix(".bin"), rows[-1]["end"])
    sequences = []
    for g in rows:
        prefix = []
        if n:
            root, _, _, action, width = g["fork"]
            if root >= archive[0]["end"] or width != 4 or not 0 <= action < width:
                raise ValueError("bad intervention")
            prefix = choices[:root] + [action]
        sequences.append(json.dumps(prefix + choices[g["start"] : g["end"]]))
    output = subprocess.check_output(
        [BINARY, "replay", role, seed], text=True, input="\n".join(sequences) + "\n"
    )
    snapshots = []
    for g, line in zip(rows, output.splitlines(), strict=True):
        replayed = json.loads(line)
        points = {}
        for k, boss in replayed["bosses"].items():
            points[k] = {name: boss.pop(name) for name in ("strength", "opening_index")}
        for b in g["bosses"].values():
            for _, (*_, a) in b["events"]:
                w = {"hit": 5, "play": 5, "finish": 3, "flash": 2, "power": 4}.get(a[0])
                if w:
                    del a[w:]
        if replayed != {k: g[k] for k in replayed}:
            raise ValueError(f"replay drift in {src} {g.get('fork')}")
        snapshots.append(points)
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for obj in [signature, *snapshots]:
            f.write(json.dumps(obj) + "\n")
    tmp.replace(out)
    return len(rows)


if __name__ == "__main__":
    total = 0
    with ThreadPoolExecutor(3) as pool:
        for i, n in enumerate(pool.map(replay, jobs())):
            total += n
            if i % 25 == 0:
                print(i + 1, total, flush=True)
    if total != 2272:
        raise ValueError("missing replays")
    print("verified", total)
