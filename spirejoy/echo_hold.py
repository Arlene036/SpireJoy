"""Replay only unused continuation streams. Their decision states were seen at training."""

import argparse
import gzip
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from echo_eval import actors
from echo_observe import BINARY, ROOT, sequences, validate_game
from joyrm.echo import EchoRewardModel
from junction_data import write
from relay_cache import paths
from rise_eval import actors as previous
from rise_replay import actions, jobs
from v9_collect import digest, read
from v9_data import decode

DIRECTORY = ROOT / "held"


def replay(job):
    split, path, n = job
    dest = DIRECTORY / split / path.name
    signature = [digest(path), digest(BINARY), n]
    if dest.exists():
        stamp, *rows = read(dest)
        if stamp != signature:
            raise ValueError("stale holdout")
        return len(rows)
    archive = read(path)
    rows = archive[n + 1 :]
    root, act = archive[1]["fork"][:2]
    streams = (8, 9) if split == "extra" else (3,)
    if [r["fork"] for r in rows] != [
        [root, act, t, a, 4] for t in streams for a in range(4)
    ]:
        raise ValueError("invalid continuation streams")
    choices = actions(path.with_suffix(".bin"), rows[-1]["end"])
    request = "".join(
        json.dumps(a) + "\n" for a in sequences(archive, rows, choices, True)
    )
    hero, seed = path.stem.split("-")
    data = subprocess.check_output(
        [BINARY, "replay", hero, seed], text=True, input=request
    )
    out = [json.dumps(signature)]
    for g, line in zip(rows, data.splitlines(), strict=True):
        fresh = json.loads(line)
        points = {
            k: {j: b[j] for j in ("strength", "opening_index")}
            for k, b in fresh["bosses"].items()
        }
        validate_game(g, fresh, points)
        out.append(json.dumps([g["fork"], fresh], separators=(",", ":")))
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(
        gzip.compress(("\n".join(out) + "\n").encode(), compresslevel=2, mtime=0)
    )
    tmp.replace(dest)
    return len(rows)


def panel():
    grouped = defaultdict(list)
    positions = {}
    judge = EchoRewardModel()
    for split, path, n in jobs():
        if not n:
            continue
        stamp, *rows = read(DIRECTORY / split / path.name)
        if stamp != [digest(path), digest(BINARY), n]:
            raise ValueError("wrong sample")
        for fork, g in rows:
            index, _, t, a, width = fork
            k = path.stem
            if (
                positions.setdefault(k, index) != index
                or width != 4
                or a != len(grouped[k]) % 4
                or t not in ((8, 9) if split == "extra" else (3,))
            ):
                raise ValueError("choice alignment")
            r = judge.evaluate(g)
            grouped[k].append([int(g["won"]), r["reward"], r.get("prior_reward", 0)])
    if len(grouped) != 144 or sum(map(len, grouped.values())) != 720:
        raise ValueError("expected 144 training menus with 720 held continuations")
    return positions, grouped


def evaluate():
    import torch

    from replica_probe import scores
    from v8_model import read_policy

    torch.set_num_threads(2)
    indices, payments = panel()
    data = []
    for k, i in indices.items():
        hero, seed = k.split("-")
        files, _ = paths("binary", hero, int(seed))
        row = next(r for r in decode(files[1]) if r["index"] == i)
        if row["n_classes"] != 4 or row["is_combat"]:
            raise ValueError("bad menu")
        data.append(
            {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in row.items()}
        )
    paths_by = {
        "binary": actors("binary")[-1],
        "rise": previous("rise")[-1],
        "echo": actors("echo")[-1],
    }
    picks = {
        k: np.argmax(scores(read_policy(p)[0].eval(), data), axis=1)
        for k, p in paths_by.items()
    }
    result = {}
    for hero in ("Ironclad", "Silent", "overall"):
        tally = Counter()
        responses = defaultdict(list)
        for i, (k, rows) in enumerate(payments.items()):
            if hero != "overall" and k.split("-")[0] != hero:
                continue
            v = np.array(rows).reshape(-1, 4, 3)
            avg = v.mean(axis=0)
            tally.update(
                menus=1,
                streams=len(v),
                changed=np.count_nonzero(v[:, :, 1] != v[:, :, 2]),
            )
            for tag in picks:
                j = picks[tag][i]
                responses[tag].append(avg[j])
                if tag != "echo":
                    e = picks["echo"][i]
                    if e != j:
                        tally[tag + "_different"] += 1
                        delta = avg[e, 1] - avg[j, 1]
                        tally[
                            tag
                            + (
                                "_better"
                                if delta > 1e-10
                                else "_worse"
                                if delta < -1e-10
                                else "_tied"
                            )
                        ] += 1
        result[hero] = {
            "counts": {key: int(value) for key, value in tally.items()},
            "metrics": {
                tag: dict(
                    zip(
                        ("win", "reward", "prior_reward"),
                        np.mean(values, axis=0).tolist(),
                        strict=True,
                    )
                )
                for tag, values in responses.items()
            },
        }
    write(
        ROOT / "hold.json",
        {"actors": {k: digest(p) for k, p in paths_by.items()}, "groups": result},
    )
    print(result["overall"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--evaluate", action="store_true")
    args = cli.parse_args()
    if args.evaluate:
        evaluate()
    else:
        total = 0
        with ThreadPoolExecutor(args.jobs) as pool:
            for i, n in enumerate(pool.map(replay, [job for job in jobs() if job[2]])):
                total += n
                if i % 10 == 0:
                    print(i, total, flush=True)
        if total != 720:
            raise ValueError("missing holdout")
        print("verified", total)
