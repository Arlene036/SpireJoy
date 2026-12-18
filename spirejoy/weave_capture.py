"""Rebuild private, enriched training traces. Keep a hash ledger without changing any rollout."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from axis_rollout import OPENINGS, actors
from flux_observe import BINARY, original
from flux_observe import ROOT as FLUX
from flux_reward import possible, term
from relay_cache import manifest, paths
from v9_collect import ROLES, digest, read

ROOT = Path("runs/weave")
OBS = ROOT / "training.json"


def save(dest, data):
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(gzip.compress(data, compresslevel=2, mtime=0))
    tmp.replace(dest)


def capture(task):
    role, seed, weights, row = task
    files, _ = paths("binary", role, seed)
    (game,) = read(files[0])
    if row["trace"] != digest(files[0]) or row["replayed"] != (
        game["won"] and any(map(possible, game["bosses"].values()))
    ):
        raise ValueError("different training trajectory")
    result = dict(row, seed=seed, raw=None)
    if not row["replayed"]:
        return result
    dest = ROOT / "train" / f"{role}-{seed}.json.gz"
    with TemporaryDirectory(dir=ROOT) as temp:
        output = Path(temp) / "sample.bin"
        data = subprocess.check_output(
            [
                BINARY,
                *weights[:2],
                role,
                str(seed),
                "train",
                str(output),
                "--draft",
                weights[2],
            ]
        )
        trace = json.loads(data)
        if (
            term(trace) != row["delayed"]
            or original(trace) != game
            or any(
                digest(a) != digest(b)
                for a, b in zip(
                    files[1:], [output, output.with_suffix(".bin.h")], strict=True
                )
            )
        ):
            raise ValueError("observer drift")
        save(dest, data)
        result["raw"] = digest(dest)
    return result


def collect(jobs):
    (ROOT / "train").mkdir(parents=True, exist_ok=True)
    obs = json.loads((FLUX / "observations.json").read_text())
    if obs["program"] != digest(BINARY) or obs["source"] != manifest("binary"):
        raise ValueError("unknown collector or source")
    weights = actors("binary")
    result = {**obs, "roles": {}}
    with ThreadPoolExecutor(jobs) as pool:
        for role in ROLES:
            tasks = [
                (role, s, weights, row)
                for s, row in zip(OPENINGS, obs["roles"][role], strict=True)
            ]
            rows = []
            for item in pool.map(capture, tasks):
                rows.append(item)
                if len(rows) % 16 == 0:
                    print(
                        role, len(rows), sum(bool(x["raw"]) for x in rows), flush=True
                    )
            result["roles"][role] = rows
    tmp = OBS.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(OBS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=2)
    collect(cli.parse_args().jobs)
