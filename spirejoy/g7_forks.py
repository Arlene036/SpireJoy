"""Supplementary intervention. Force each legal action once, continue greedily at 2x."""

import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g6_build import replace
from g7_build import BIN
from g7_build import WORK as BUILD
from g7_controls import STARTS as PANEL
from g7_run import OUT, ROLES, check, digest, read, weights, write
from kg_report import GRAPH, Joy16RewardModel, Pulse, load_vocab, observe_run

EXE = BIN.with_name("embedfork")
DEST = OUT / "fork"
STARTS = PANEL[::5]
RESULT = Path("results/graph7-fork.json")


def build(source="embedded", target="embedfork", *, root=BUILD):
    src = (root / f"examples/{source}.rs").read_text()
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
    p = root / f"examples/{target}.rs"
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
            target,
            "-j",
            "2",
        ],
        cwd=root,
        check=True,
    )


def recommendations(p, q):
    i, _, _, raw, _, z = q
    if p[-1] != i or p[3] != np.argmax(z):
        raise ValueError("unmatched action")
    return [int(np.argmax(raw)), p[3]]


def select(g):
    for j, (p, q) in enumerate(zip(g["picks"], g["kg"], strict=True)):
        y = recommendations(p, q)
        if y[0] != y[1]:
            return j, y
    return None


def run_one(
    job, *, dest=DEST, exe=EXE, actor="embed7", head=OUT / "active/relation.json"
):
    h, s, g, j, a = job
    p = g["picks"][j]
    f = dest / f"{h}-{s}-{a}.gz"
    if not f.exists():
        b, c, d = weights(actor)
        raw = subprocess.check_output(
            [exe, b, c, h, str(s), "trace-eval", "-", "--draft", d],
            env=dict(
                os.environ,
                SPIRE_RELATION=str(head),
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
    check("active")
    src = OUT / "active"
    DEST.mkdir(exist_ok=True)
    info = {
        "actor": list(map(digest, weights("embed7"))),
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
        delta = z[:, 1, :] - z[:, 0, :]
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
