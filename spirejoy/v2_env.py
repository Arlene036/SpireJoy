"""Store complete run records and replay old annotations without changing their labels."""

import gzip
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from panel import check

ROOT = Path("runs/v2")
ROLES = ("Ironclad", "Silent")
DEV = tuple(random.Random(85321).sample(range(12000000, 13000000), 32))
TEST = tuple(random.Random(78551).sample(range(13000000, 14000000), 1000))


def store(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".part").write_bytes(
        gzip.compress(json.dumps(d, separators=(",", ":")).encode(), compresslevel=2)
    )
    path.with_suffix(".part").replace(path)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(role, seed, actor=None, soft=False, fork=None, paired=False, observe=False):
    if paired:
        if fork or soft:
            raise ValueError("Paired test uses greedy combat and first divergence")

        def fork(p, path):
            return p["selected"] != p["teacher"]

    with subprocess.Popen(
        ["target/release/examples/build_agent"] + (["--observe"] if observe else []),
        stdin=-1,
        stdout=-1,
        text=True,
        env=dict(os.environ, STS2_COMBAT_LOG="1") if observe else None,
        stderr=subprocess.DEVNULL if observe else None,
    ) as proc:

        def send(a):
            print(a, file=proc.stdin, flush=True)

        def roll(path, history, can_save, reference=False):
            while True:
                p = json.loads(proc.stdout.readline())
                if "outcome" in p:
                    if p["outcome"] not in ("won", "lost"):
                        raise RuntimeError((role, seed, p.get("error")))
                    assert p["trace"][: len(history)] == history
                    return dict(p, role=role, seed=seed, path=path, soft=soft)
                history.extend(p.pop("history"))
                p["seen"] = len(history)
                p["selected"] = (
                    p["teacher"]
                    if actor is None or reference
                    else int(actor(role, p, history, path))
                )
                assert 0 <= p["selected"] < len(p["actions"])
                if can_save and fork is not None and fork(p, path):
                    can_save = False
                    p["saved"] = True
                path.append(p)
                send(("save " if p.get("saved") else "") + str(p["selected"]))

        try:
            send(f"{role} {seed} {'soft' if soft else 'greedy'}")
            d = roll([], [], True)
            for j, p in enumerate(d["path"]):
                if p.get("saved"):
                    d["siblings"] = []
                    for a in range(len(p["actions"])):
                        if a == p["selected"] or (paired and a != p["teacher"]):
                            continue
                        send(a)
                        sibling = roll(
                            d["path"][:j] + [dict(p, selected=a)],
                            d["trace"][: p["seen"]],
                            False,
                            reference=paired,
                        )
                        d["siblings"].append(sibling)
                    break
            if paired:
                siblings = d.pop("siblings", [])
                assert len(siblings) == int(
                    any(p["teacher"] != p["selected"] for p in d["path"])
                )
                base = siblings[0] if siblings else d
                # Strip sampling metadata when storing the baseline prefix.
                refpath = [
                    {
                        key: v
                        for key, v in p.items()
                        if key not in ("new", "logprob", "v", "saved")
                    }
                    for p in base["path"]
                ]
                assert all(p["selected"] == p["teacher"] for p in refpath)
                d = dict(d, reference=dict(base, path=refpath))
            send("done")
            send("quit")
            return d
        finally:
            if proc.poll() is None:
                proc.stdin.close()


def batch(fn, jobs, workers=6):
    check()
    with ThreadPoolExecutor(workers) as pool:
        tasks = [pool.submit(fn, *job) for job in jobs]
        for i, f in enumerate(as_completed(tasks), 1):
            print(i, len(tasks), f.result(), flush=True)


def ratings():
    sources = json.loads(Path("runs/joy_sources.json").read_text())
    scores = {}
    notes = {}
    files = sorted(
        (Path.home() / "Downloads").glob("spirejoy-ratings*.json"),
        key=lambda f: f.stat().st_mtime,
    )
    for f in files:
        d = json.loads(f.read_text())
        if d.get("version") != "spirejoy-blind-v1":
            continue
        for k, v in d["ratings"].items():
            if k in sources and type(v) is int and 0 <= v <= 5:
                scores[k] = v
        notes.update({k: v for k, v in d.get("notes", {}).items() if k in sources})
    assert scores
    out = {
        k: {
            "score": v,
            "note": notes.get(k, ""),
            "mode": sources[k][0],
            "old": sources[k][1],
        }
        for k, v in scores.items()
    }
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "feedback.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def replay(key, meta):
    role, s = key.split("-")
    if meta["mode"] == "teacher":
        old = json.loads(Path(f"runs/frozen1000/{key}.json").read_text())
        picks = old["picks"]
    else:
        src = json.loads(Path(f"runs/fork2/test/{key}.json").read_text())
        if src["selected"] != "joint":
            return key, "legacy combat adapter, separate review"
        old = src["arms"]["joint"]
        picks = old["choices"]
    seq = iter(picks)

    def actor(role, p, history, path):
        if p["type"] != 10:
            return p["teacher"]
        prev = next(seq)
        for k in ("deck", "cards", "actions", "floor"):
            assert prev[k] == p[k], (key, k)
        return prev["selected"]

    d = run(role, int(s), actor)
    assert (
        next(seq, None) is None
        and d["outcome"] == old["outcome"]
        and [x[:9] for x in d["trace"]] == old["trace"]
    )
    store(ROOT / "review" / f"{key}.gz", d)
    return key, len(d["deck"])


def base(role, seed):
    f = ROOT / "dev_base" / f"{role}-{seed}.gz"
    if not f.exists():
        store(f, run(role, seed))
    return role, seed, load(f)["outcome"]


if __name__ == "__main__":
    batch(replay, list(ratings().items()))
    batch(base, [(c, s) for s in DEV for c in ROLES])
