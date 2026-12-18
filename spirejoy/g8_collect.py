"""On-policy exploration with chronological paired suffix replays for every legal action."""

import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g7_build import WORK, replace
from g7_controls import STARTS as LAST
from g7_high import HIGH
from joy16_rewards import PACKAGE
from kg_run import ROLES, ROOT, digest, read, weights, write

OUT = Path("runs/g8")
DATA = OUT / "online"
SIM = WORK / "target/release/examples/online8"
TRAIN = list(range(99115000, 99115032))
TEST = list(range(99387000, 99387020)) + list(range(99456000, 99456020))
EPS = 0.16
ARMS = {
    "start": HIGH,
    "win": "win8",
    "joy": "joy8",
    "off": "joy8",
    "gate": "gate8",
    "gate_off": "gate8",
}
PLAN = {
    "train": TRAIN,
    "test": TEST,
    "arms": ARMS,
    "primary": ["gate-win", "gate-joy", "gate-gate_off"],
    "endpoints": [
        "high_per_start",
        "high_per_win",
        "wins_per_start",
        "with_transfer_per_start",
    ],
    "gain": 4,
    "temperature": 1.5,
    "epsilon": EPS,
    "reps": 2,
}


def build():
    # Fork sampling has an independent RNG. Preserve deck chronology across branches.
    src = (WORK / "examples/embedded.rs").read_text()
    t = replace(
        src,
        [
            (
                "struct Root {",
                "struct Root {\norder: Vec<(u32,String,usize)>, resume:u64,",
            ),
            (
                "struct PathState {",
                "struct PathState {\norder: Vec<(u32,String,usize)>,",
            ),
            (
                "        order: Vec<(u32, String, usize)>,",
                "        pub order: Vec<(u32, String, usize)>,",
            ),
            (
                "let mut kg = prior::Prior::new();",
                "let mut kg = prior::Prior::new(); kg.order=path.order;",
            ),
            (
                "let path = PathState {\n        env,",
                "let path = PathState {order:vec![],\n        env,",
            ),
            ("env: r.env.clone(),", "order:r.order.clone(),env: r.env.clone(),"),
            (
                "env: path.env.clone(),",
                "order:kg.order.clone(),resume:path.rng,env: path.env.clone(),",
            ),
            (
                "for x in &mut z {\n                                *x /= 1.5;\n                            }",
                f"""for x in &mut z {{*x/=1.5;}}
        let n=z.len() as f64;
        z=softmax(&z).into_iter().map(|p|((1.-{EPS})*p+{EPS}/n).ln() as f32).collect();""",
            ),
            ("let mut seen = 0u64;", "let mut seen = 0u64;let mut sum_weight=0u64;"),
            (
                "let take = match self.replay_root {",
                """let take=if mode=="cal" && z.len()>1 && path.first.is_none(){
        let x = kg.rows.last().unwrap()[4].as_array().unwrap();
        let weight=if x.iter().zip(softmax(&z)).any(|(v,p)|p<0.12 && v[4].as_f64().unwrap()>0.){4}else{1};
        sum_weight+=weight;
        next(&mut schedule)%sum_weight < weight
        } else { match self.replay_root {""",
            ),
            (
                'if path.first.is_none() && take {\n                            if mode == "sweep" {',
                """};
        if path.first.is_none() && take {
            if mode=="sweep" || mode=="cal"{""",
            ),
            (
                "None => period > 0 && next(&mut schedule).is_multiple_of(period),\n                        };",
                "None => period > 0 && next(&mut schedule).is_multiple_of(period),\n                        }",
            ),
            ("_ => 0..4,", "_ => 0..2,"),
            (
                "let stream = next(&mut streams);",
                "let stream = if rep==0 {r.resume} else {next(&mut streams)};",
            ),
            (
                "for (act, r) in roots {",
                "if let Some(mut f)=writer.rows.take(){f.flush()?;} for (act, r) in roots {",
            ),
        ],
    )
    path = WORK / "examples/online8.rs"
    path.write_text(t)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "online8",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )


def manifest():
    folder = ROOT / HIGH
    if (
        digest(folder / "relation.json")
        != json.loads((folder / "summary.json").read_text())["relation"]
    ):
        raise ValueError("adapter")
    if len({*TRAIN, *TEST, *LAST}) != len(TRAIN) + len(TEST) + len(LAST):
        raise ValueError("overlap")
    return {
        "plan": PLAN,
        "sim": digest(SIM),
        "graph": digest(WORK / "examples/solo.json"),
        "actors": list(map(digest, weights(HIGH))),
        "head": digest(folder / "relation.json"),
        "rm": digest(PACKAGE),
    }


def verify(g, branches):
    if g.get("cap") or any(b.get("cap") for b in branches):
        raise ValueError("cap")
    if not branches:
        if any(len(p[2]) > 1 for p in g["picks"]):
            raise ValueError("unforked")
        return
    i, act, _, _, n = branches[0]["fork"]
    if [b["fork"] for b in branches] != [
        [i, act, r, a, n] for r in range(2) for a in range(n)
    ]:
        raise ValueError("support")
    j = next(j for j, p in enumerate(g["picks"]) if p[-1] == i)
    p = g["picks"][j]
    if n != len(p[2]) or act != p[0] or n < 2:
        raise ValueError("bad root")
    factual = branches[p[3]]
    for key in ["won", "floor", "deck", "bosses"]:
        if factual[key] != g[key]:
            raise ValueError(("drift", key))
    for key in ["picks", "kg"]:
        trim = (lambda v: v[:4]) if key == "picks" else (lambda v: v[1:])
        if list(map(trim, factual[key])) != list(map(trim, g[key][j + 1 :])):
            raise ValueError(("suffix mismatch", key))


def collect(job):
    h, s = job
    dest = DATA / f"{h}-{s}.gz"
    b = dest.with_suffix(".bin")
    if b.exists() and dest.exists():
        g, *rest = read(dest)
        verify(g, rest)
        return
    a, c, d = weights(HIGH)
    tmp = b.with_suffix(".pending")
    raw = subprocess.check_output(
        [SIM, a, c, h, str(s), "trace-cal", tmp, "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(ROOT / HIGH / "relation.json")),
    )
    g, *rest = map(json.loads, raw.splitlines())
    verify(g, rest)
    tmp.replace(b)
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(dest)
    print(h, s, g["won"], len(rest), flush=True)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    build()
    write(OUT / "lock.json", manifest())
    with ThreadPoolExecutor(11) as pool:
        list(pool.map(collect, [(h, s) for s in TRAIN for h in ROLES]))
    write(OUT / "lock.json", manifest())


if __name__ == "__main__":
    main()
