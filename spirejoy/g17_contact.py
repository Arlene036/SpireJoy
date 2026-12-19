"""Matched replay saving the first opportunity to play each root choice, regardless of action."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g11_eval import wait_for
from g17_audit import offered
from g17_collect import (
    BUILD,
    DATA,
    FOLDER,
    HEAD,
    OUT,
    REPS,
    ROLES,
    SOURCE,
    START,
    TRAIN,
    choose,
    digest,
    read,
    replace,
    weights,
    write,
)
from prism_cache import draw, stream
from v9_data import decode

SRC = BUILD / "examples/contact17.rs"
BIN = BUILD / "target/release/examples/contact17"
CACHE = OUT / "first"


def build():
    SRC.write_text(
        replace(
            SOURCE.read_text(),
            [
                ("struct Writer {", "struct Writer { focus: Option<i16>,"),
                ("let mut writer = Writer {", "let mut writer = Writer {focus:None,"),
                (
                    "let path = PathState {\n                    order: r.order.clone(),",
                    """
        let p=natural["picks"].as_array().unwrap().iter().find(|p|p[4]==r.index).unwrap();
        let opt=&p[2][a];
        writer.focus=if rep>0 && opt[0]==17 {Some(opt[1].as_i64().unwrap() as i16)}else{None};
        let path = PathState {
                    order: r.order.clone(),""",
                ),
                (
                    "let take = (next(&mut self.rng) % remain[t] as u64) < budget[t] as u64;",
                    """
        let take=if natural {
            (next(&mut self.rng) % remain[t] as u64) < budget[t] as u64
        }else if let Some(vid)=self.focus {
            let hit=row.is_combat && dtype==1 && z.len()>1 &&
                row.cls_tok.iter().zip(&row.cls_kind).any(|(&pos,&k)|matches!(k,1|2) && row.cat[pos as usize * 32+17]==vid);
            if hit {self.focus=None;}
            hit
        }else{false};""",
                ),
            ],
        )
    )
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", SRC], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--example",
            "contact17",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def validate(g, lines, path, role, s):
    roots = choose(g, role, s)
    rng = stream(s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344) ^ 0x41ED7AC5)
    seeds = {(i, r): next(rng) for i in roots for r in REPS}
    menus = {p[-1]: p[2] for p in g["picks"]}
    it = iter(decode(path))
    row = next(it, None)
    for b in lines:
        if row is None or row["index"] >= b["end"]:
            continue
        i, _, r, a, _ = b["fork"]
        kind, vid = menus[i][a]
        if not (
            r in REPS
            and kind == 17
            and offered(row, vid)
            and row["index"] >= b["start"]
            and row["sample"]
        ):
            raise ValueError("row outside a real choice window")
        ticks = stream(seeds[i, r])
        for _ in range(row["index"] - b["start"]):
            next(ticks)
        if draw(row["logits"], next(ticks)) != row["a"]:
            raise ValueError("action drift")
        yield b, row
        row = next(it, None)
    if row is not None:
        raise ValueError("unexpected decisions")


def collect(job):
    role, s = job
    src = DATA / f"{role}-{s}.gz"
    wait_for(src)
    g, *lines = read(src)
    dest = CACHE / f"{role}-{s}.bin"
    tmp = dest.with_suffix(".pending")
    if not dest.exists():
        a, c, d = weights(START)
        raw = subprocess.check_output(
            [BIN, a, c, role, str(s), "trace-cal", tmp, "--draft", d],
            env=dict(
                os.environ,
                SPIRE_ROOTS=json.dumps(choose(g, role, s)),
                SPIRE_RELATION=str(HEAD),
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
        if list(map(json.loads, raw.splitlines())) != [g, *lines] or digest(
            tmp
        ) != digest(FOLDER / dest.name):
            raise ValueError("replay changed a trajectory")
        Path(str(tmp) + ".tail").replace(dest)
        tmp.unlink()
    n = sum(1 for _ in validate(g, lines, dest, role, s))
    print(role, s, n, flush=True)
    return [digest(src), digest(dest), n]


def spec():
    return {
        "code": digest(Path(__file__)),
        "source": digest(SRC),
        "executable": digest(BIN),
        "inputs": digest(OUT / "plan.json"),
        "audit": digest(Path("g17_audit.py")),
    }


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        CACHE.mkdir(exist_ok=True)
        write(CACHE / "plan.json", spec())
        jobs = [(h, s) for s in TRAIN for h in ROLES]
        with ThreadPoolExecutor(int(sys.argv[1])) as pool:
            write(
                CACHE / "records.json",
                dict(
                    zip(
                        [f"{h}-{s}" for h, s in jobs],
                        pool.map(collect, jobs),
                        strict=True,
                    )
                ),
            )
