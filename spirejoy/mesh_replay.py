"""Replay captured simulator actions with the zone observer. Check every historical event."""

import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import wake_observe
from echo_observe import sequences
from mesh_observe import OBSERVER, strip
from mesh_rewards import ROOT
from rise_replay import actions
from v9_collect import digest, read

DATA = ROOT / "zone-traces"


def replay(job):
    split, src, n = job
    role, seed = src.stem.split("-")
    original = wake_observe.ROOT / "capture" / split / src.name
    stamp, *games = read(original)
    if stamp != [digest(src), digest(wake_observe.BINARY), n]:
        raise ValueError("cannot verify previous observer")
    path = DATA / split / src.name
    meta = [digest(original), digest(OBSERVER)]
    if path.is_file():
        sig, *logs = read(path)
        if sig != meta:
            raise ValueError("observer or trajectory changed")
    else:
        archive = read(src)
        rows = archive[1:] if n else archive[:1]
        choices = actions(src.with_suffix(".bin"), rows[-1]["end"])
        request = "".join(
            json.dumps(a) + "\n" for a in sequences(archive, rows, choices, n)
        )
        out = subprocess.check_output(
            [OBSERVER, "replay", role, seed], input=request, text=True
        )
        logs = [json.loads(line) for line in out.splitlines()]
    if [strip(g) for g in logs] != games:
        raise ValueError("zone observer changed simulator history")
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(
            gzip.compress(
                (json.dumps(meta) + "\n" + out).encode(), compresslevel=2, mtime=0
            )
        )
        tmp.replace(path)
    return len(games)


def traces():
    for split, src, n in wake_observe.jobs():
        path = DATA / split / src.name
        proof, *logs = read(path)
        if proof != [
            digest(wake_observe.ROOT / "capture" / split / src.name),
            digest(OBSERVER),
        ]:
            raise ValueError("stale zone records")
        for i, g in enumerate(logs):
            yield split, src.stem, i, i < (n or 1), g


if __name__ == "__main__":
    total = 0
    with ThreadPoolExecutor(2) as pool:
        for i, n in enumerate(pool.map(replay, wake_observe.jobs())):
            total += n
            if i % 45 == 0:
                print(i, total, flush=True)
    print("verified", total)
    if total != 3248:
        raise ValueError("missing or duplicate replay")
