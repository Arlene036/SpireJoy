"""Supplementary intervention. Force each legal action once, continue greedily at 2x."""

import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g6_build import BIN, BUILD, replace
from g6_panel import FOLDER, PANEL, validate
from g6_run import OUT, ROLES, digest, read, weights, write
from kg_rank import rank
from kg_report import GRAPH, Joy16RewardModel, Pulse, load_vocab, observe_run

EXE = BIN.with_name("relfork")
DEST = OUT / "fork"
STARTS = PANEL[::4]
RESULT = Path("results/graph6-fork.json")


def build():
    src = (BUILD / "examples/relate.rs").read_text()
    src = replace(
        src,
        [
            (
                "counts[usize::from(row.is_combat)] += 1;",
                """let c=if d.dtype == dt::CARD_REWARD && std::env::var("SPIRE_INDEX").ok().and_then(|s| s.parse::<usize>().ok())==Some(writer.count){
        assert_eq!(mode,"eval");
        let alt=std::env::var("SPIRE_OPTION").unwrap().parse::<usize>().unwrap();
        assert!(alt<z.len());
        alt
    }else{c};
    counts[usize::from(row.is_combat)] += 1;""",
            )
        ],
    )
    p = BUILD / "examples/relfork.rs"
    p.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", p], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "relfork",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def recommendations(p, q):
    _, _, offers, c, index = p
    i, _, d, z = q
    if index != i:
        raise ValueError("index")
    y = [
        int(
            rank(
                np.array(z, np.float32), np.array(d, np.float32) * s, offers, False
            ).argmax()
        )
        for s in (0, 0.5, 1, 1.5)
    ]
    if y[2] != c:
        raise ValueError("bad greedy action")
    return y


def select(g):
    for j, (p, q) in enumerate(zip(g["picks"], g["kg"], strict=True)):
        y = recommendations(p, q)
        if y[0] != y[2]:
            return j, y
    return None


def run_one(job):
    h, s, g, j, a = job
    p = g["picks"][j]
    f = DEST / f"{h}-{s}-{a}.gz"
    if not f.exists():
        b, c, d = weights("rel6strong")
        raw = subprocess.check_output(
            [EXE, b, c, h, str(s), "trace-eval", "-", "--draft", d],
            env=dict(
                os.environ,
                SPIRE_RELATION=str(FOLDER / "strong/relation.json"),
                SPIRE_INDEX=str(p[-1]),
                SPIRE_OPTION=str(a),
            ),
        )
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(raw, mtime=0))
        tmp.replace(f)
    (after,) = read(f)
    if a == p[3] and g != after:
        raise ValueError("factual replay failed")
    if (
        after["picks"][:j] != g["picks"][:j]
        or after["picks"][j] != [*p[:3], a, p[-1]]
        or after["kg"][: j + 1] != g["kg"][: j + 1]
    ):
        raise ValueError("prefix drift")
    for q, k in zip(after["picks"][j + 1 :], after["kg"][j + 1 :], strict=True):
        recommendations(q, k)
    print(h, s, j, a, after["won"], flush=True)


def main():
    build()
    src = validate("strong")
    DEST.mkdir(exist_ok=True)
    info = {
        "actor": list(map(digest, weights("rel6strong"))),
        "head": digest(src / "relation.json"),
        "sim": digest(EXE),
        "starts": STARTS,
        "protocol": "first different 0 vs 2",
    }
    write(DEST / "config.json", info)
    roots = []
    jobs = []
    for s in STARTS:
        for h in ROLES:
            (g,) = read(src / f"{h}-{s}.gz")
            match = select(g)
            if match is None:
                continue
            j, y = match
            n = len(g["picks"][j][2])
            roots.append((h, s, n, y))
            jobs.extend((h, s, g, j, a) for a in range(n))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run_one, jobs))
    judge = Joy16RewardModel()
    roles = json.loads(GRAPH.read_text())["roles"]
    v = load_vocab()
    out = {"inputs": info, "runs": len(jobs), "results": {}}
    for hero in ROLES:
        pulse = Pulse(hero)
        data = []
        caps = 0
        for h, s, n, y in roots:
            if h != hero:
                continue
            scores = []
            for a in range(n):
                (q,) = read(DEST / f"{h}-{s}-{a}.gz")
                caps += int(bool(q.get("cap")))
                q.pop("kg")
                row = observe_run(q, h, "joy16", judge, pulse, v, roles)
                scores.append([row["wins"], row["high"], row["reward"]])
            data.append(np.array(scores)[y])
        z = np.asarray(data)
        delta = z[:, 2, :] - z[:, 0, :]
        out["results"][hero] = {
            "roots": len(z),
            "caps": caps,
            "doses": z.sum(0).tolist(),
            "better": (delta > 1e-7).sum(0).tolist(),
            "worse": (delta < -1e-7).sum(0).tolist(),
        }
    write(RESULT, out)
    print(out["results"])


if __name__ == "__main__":
    main()
