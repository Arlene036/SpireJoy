"""Replay only unused continuation streams. Their decision states were seen at training."""

from collections import Counter, defaultdict

import numpy as np

import tandem_data
from echo_eval import actors as previous
from echo_hold import DIRECTORY
from echo_observe import BINARY
from joyrm.tandem import TandemRewardModel
from junction_data import write
from relay_cache import paths
from rise_replay import jobs
from tandem_collect import OUT, ROOT
from tandem_eval import actors
from v9_collect import digest, read
from v9_data import decode


def panel():
    grouped = defaultdict(list)
    positions = {}
    judge = TandemRewardModel()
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
            grouped[k].append([int(g["won"]), r["reward"], r.get("echo_reward", 0)])
    if len(grouped) != 144 or sum(map(len, grouped.values())) != 720:
        raise ValueError("expected 144 training menus with 720 held continuations")
    initial = {(k, idx): grouped[k] for k, idx in positions.items()}
    for m in tandem_data.load():
        k, idx = m["key"], m["idx"]
        if (k, idx) in initial:
            raise ValueError("repeated menu")
        games = read(tandem_data.CACHE / (k + "-test.gz"))
        raw = read(OUT / (k + ".gz"))[13:]
        if len(games) != 4:
            raise ValueError("missing held choices")
        values = []
        for i, (g, logged) in enumerate(zip(games, raw, strict=True)):
            if (
                logged["fork"] != [idx, m["act"], 3, i, 4]
                or logged["won"] != g["won"]
                or logged["deck"] != g["deck"]
            ):
                raise ValueError("misaligned test suffix")
            r = judge.evaluate(g)
            values.append([int(g["won"]), r["reward"], r.get("echo_reward", 0)])
        initial[k, idx] = values
    if len(initial) != 160 or sum(map(len, initial.values())) != 784:
        raise ValueError("incomplete menu test")
    return initial


def evaluate(
    payments=None, paths_by=None, root=ROOT, current="tandem", reference="echo"
):
    import torch

    from replica_probe import scores
    from v8_model import read_policy

    torch.set_num_threads(2)
    if payments is None:
        payments = panel()
    data = []
    for k, i in payments:
        hero, seed = k.split("-")
        files, _ = paths("binary", hero, int(seed))
        row = next(r for r in decode(files[1]) if r["index"] == i)
        if row["n_classes"] != 4 or row["is_combat"]:
            raise ValueError("bad menu")
        data.append(
            {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in row.items()}
        )
    paths_by = paths_by or {
        "binary": actors("binary")[-1],
        "echo": previous("echo")[-1],
        "tandem": actors("tandem")[-1],
    }
    picks = {
        k: np.argmax(scores(read_policy(p)[0].eval(), data), axis=1)
        for k, p in paths_by.items()
    }
    result = {}
    for hero in ("Ironclad", "Silent", "overall"):
        tally = Counter()
        responses = defaultdict(list)
        for i, ((k, _), rows) in enumerate(payments.items()):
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
                if tag != current:
                    e = picks[current][i]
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
                        ("win", "reward", reference + "_reward"),
                        np.mean(values, axis=0).tolist(),
                        strict=True,
                    )
                )
                for tag, values in responses.items()
            },
        }
    write(
        root / "hold.json",
        {"actors": {k: digest(p) for k, p in paths_by.items()}, "groups": result},
    )
    print(result["overall"])


if __name__ == "__main__":
    evaluate()
