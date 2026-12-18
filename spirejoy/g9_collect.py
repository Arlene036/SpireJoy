"""Cover unseen offers and support regimes with chronological all-action replays."""

import gzip
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g7_build import WORK, replace
from g8_collect import DATA as BASE
from g8_collect import (
    HIGH,
    ROLES,
    ROOT,
    TRAIN,
    digest,
    manifest,
    read,
    verify,
    weights,
    write,
)
from g8_collect import OUT as PREVIOUS
from g8_collect import TEST as LAST
from g8_data import mix

OUT = Path("runs/g9")
DATA = OUT / "suffixes"
SIM = WORK / "target/release/examples/cover9"
TEST = list(range(100219000, 100219024)) + list(range(100632000, 100632024))
ADDED = 3
PLAN = {
    "starts": TEST,
    "added": ADDED,
    "reps": 2,
    "primary": ["wide-win", "wide-sparse", "wide-off"],
    "extra": ["balanced", "balanced_off"],
    "base_gain": [4, 5, 6, 7, 8],
}


def compile_sim():
    source = (WORK / "examples/online8.rs").read_text()
    src = replace(
        source,
        [
            ("struct Root {", "struct Root {\nact: u8,"),
            ("BTreeMap<u8, Root>", "BTreeMap<usize, Root>"),
            (
                "let mut visits = ",
                """let selected: Vec<usize> = serde_json::from_str(&std::env::var("SPIRE_ROOTS").unwrap_or_else(|_| "[]".into())).unwrap();
        let mut visits = """,
            ),
            (
                "if path.first.is_none() && take {",
                """let take=if mode=="cal" { selected.contains(&writer.count) } else { take };
        if path.first.is_none() && take {""",
            ),
            ('if mode == "sweep" || mode == "cal" {', 'if mode == "sweep" {'),
            (
                "roots.insert(\n                                d.act,\n                                Root {",
                "roots.insert(writer.count,Root {act:d.act,",
            ),
            ("for (act, r) in roots {", "for (_, r) in roots {let act=r.act;"),
        ],
    )
    p = WORK / "examples/cover9.rs"
    p.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", p], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "cover9",
            "--offline",
            "--locked",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )


def buckets(p, row):
    """All card IDs are anonymous equality keys used only to spread the replay budget."""
    act, _, opts, _, _ = p
    _, _, _, _, xs, z = row
    levels = set()
    for (kind, v), x, logp in zip(opts, xs, mix(z), strict=True):
        if kind != 17:
            continue
        support = int(x[4] > 0) + int(x[5] >= 0.5)
        need = int(x[0] > 0)
        confidence = int(logp < -2.120263536) + int(logp < -2.995732274)
        levels.update({(0, v), (1, v, support), (2, act, support, need, confidence)})
    return sorted(levels)


def schedule(entries, budget=ADDED):
    pool = {}
    counts = Counter()
    chosen = {k: [] for k in entries}
    stages = {k: set() for k in entries}
    for k, (picks, kg, old) in entries.items():
        for p, q in zip(picks, kg, strict=True):
            if p[-1] != q[0]:
                raise ValueError("misaligned")
            if len(p[2]) < 2:
                continue
            levels = buckets(p, q)
            if p[-1] == old:
                counts.update(levels)
                stages[k].add(p[0])
            else:
                pool[k, p[-1]] = (p[0], levels)

    def value(key):
        act, levels = pool[key]
        K = (8.0, 3.0, 1.0)
        return float(act not in stages[key[0]]) * 1.5 + sum(
            K[u[0]] / (1 + counts[u]) ** 2 for u in levels
        )

    for turn in range(budget):
        # One additional choice per run in each pass. Take rare contexts first.
        todo = {k: v for k, v in pool.items() if len(chosen[k[0]]) == turn}
        while todo:
            k, i = max(todo, key=value)
            act, levels = pool.pop((k, i))
            counts.update(levels)
            chosen[k].append(i)
            stages[k].add(act)
            todo = {key: v for key, v in todo.items() if key[0] != k}
    return {k: sorted(roots) for k, roots in chosen.items()}


def planned():
    if manifest() != json.loads((PREVIOUS / "lock.json").read_text()) or set(
        TEST
    ) & set(TRAIN + LAST):
        raise ValueError("invalid source or held-out starts")
    jobs = {}
    for h in ROLES:
        entries = {}
        for s in TRAIN:
            g, b, *_ = read(BASE / f"{h}-{s}.gz")
            entries[s] = (g["picks"], g["kg"], b["fork"][0])
        jobs[h] = schedule(entries)
    return {f"{h}-{s}": jobs[h][s] for s in TRAIN for h in ROLES}


def lock(jobs):
    return {
        "plan": PLAN,
        "roots": jobs,
        "parent": manifest(),
        "sim": digest(SIM),
        "cache": {k: [digest(BASE / (k + d)) for d in (".bin", ".gz")] for k in jobs},
    }


def split(g, branches, indices):
    groups = {i: [] for i in indices}
    for b in branches:
        groups[b["fork"][0]].append(b)
    for bucket in groups.values():
        verify(g, bucket)
    return groups


def collect(job):
    k, indices = job
    h, s = k.split("-")
    f = DATA / (k + ".gz")
    g = read(BASE / f.name)[0]
    if f.is_file():
        split(g, read(f), indices)
        return
    a, b, d = weights(HIGH)
    row = DATA / (k + ".pending")
    raw = subprocess.check_output(
        [SIM, a, b, h, s, "trace-cal", row, "--draft", d],
        env=dict(
            os.environ,
            SPIRE_RELATION=str(ROOT / HIGH / "relation.json"),
            SPIRE_ROOTS=json.dumps(indices),
        ),
    )
    first, *lines = raw.splitlines()
    if json.loads(first) != g or digest(row) != digest(
        (BASE / f.name).with_suffix(".bin")
    ):
        raise ValueError(("factual drift", k))
    branches = list(map(json.loads, lines))
    split(g, branches, indices)
    row.write_bytes(gzip.compress(b"\n".join(lines) + b"\n", compresslevel=2, mtime=0))
    row.replace(f)
    print(k, len(indices), len(branches), flush=True)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    jobs = planned()
    compile_sim()
    write(OUT / "lock.json", lock(jobs))
    print("scheduled", sum(map(len, jobs.values())), flush=True)
    with ThreadPoolExecutor(11) as pool:
        list(pool.map(collect, jobs.items()))
    write(OUT / "lock.json", lock(jobs))


if __name__ == "__main__":
    main()
