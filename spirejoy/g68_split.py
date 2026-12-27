"""Post-test replay. Split low-temperature card ranking from the take decision."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from g57_uid import install

if __name__ in ("__main__", "__mp_main__"):
    install()

from g26_eval import HEROES, encode
from g39_build import WORK, one
from g67_eval import replay
from g68_eval import file, read
from g68_mix import patch
from g68_play import ARMS, BASE, TEST, settings, stamp
from g68_transfer import FIELDS, difference
from v8_collect import digest

BIN = WORK / "target/release/examples/split68"
SPLIT = r"""
                    if family60==1 {
                        let mode68=std::env::var("SPIRE_SPLIT68").unwrap();
                        let cards: Vec<_>=(0..z.len()).filter(|&i|row.cls_kind[i]==17).collect();
                        let mut cold=z.clone();
                        for x in &mut cold {*x/=0.35;}
                        let keep_gate=mode68=="rank";
                        if !cards.is_empty() {
                            let warm_mass=logsum47(&z,&cards);
                            let cold_mass=logsum47(&cold,&cards);
                            let mut mixed=if keep_gate {z.clone()} else {cold.clone()};
                            for &i in &cards {
                                mixed[i]=if keep_gate {cold[i]-cold_mass+warm_mass}
                                    else {z[i]-warm_mass+cold_mass};
                            }
                            let gate=softmax(if keep_gate {&z} else {&cold});
                            let rank=softmax(if keep_gate {&cold} else {&z});
                            let out=softmax(&mixed);
                            let mass:f64=cards.iter().map(|&i|gate[i]).sum();
                            let norm:f64=cards.iter().map(|&i|rank[i]).sum();
                            for i in 0..z.len() {
                                let expect=if row.cls_kind[i]==17 {rank[i]*mass/norm}else{gate[i]};
                                assert!((out[i]-expect).abs()<1e-5);
                            }
                            z=mixed;
                        } else if !keep_gate {z=cold;}
                    }
"""


def build():
    src = WORK / "examples/split68.rs"
    anchor = '                    let c = if mode == "eval" || mode == "panel" {'
    src.write_text(
        one(patch(src.with_name("scratch39.rs").read_text()), anchor, SPLIT + anchor)
    )
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "split68",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )


def setup(key, h, s):
    arm, mode = key.split("-")
    if arm != "full" or mode not in ("rank", "gate"):
        raise ValueError("unknown split")
    cmd, env = settings(arm, h, s)
    cmd[0] = BIN
    env["SPIRE_SPLIT68"] = mode
    return cmd, env


def sample(job):
    r = replay(job, setup, ARMS)
    return {k: r[k] for k in (*FIELDS, "opening", "hero", "trace54", "picks")}


def main(n):
    build()
    ref = read("full")
    cold = BASE / "draft-temp-0.35.jsonl"
    with cold.open() as fp:
        header = json.loads(next(fp))
        prior = list(map(json.loads, fp))
    if (
        header["full"] != stamp("full")
        or header["temperature"] != 0.35
        or [(r["opening"], r["hero"]) for r in prior]
        != [(s, h) for s in TEST for h in HEROES]
    ):
        raise ValueError("wrong cold arm")
    meta = {
        "source": digest(Path(__file__)),
        "full": stamp("full"),
        "input": digest(file("full")),
        "cold": digest(cold),
        "binary": digest(BIN),
    }
    out = {"source": meta, "results": {}, "files": {}}
    data = {
        "unit": ref,
        "cold": {h: [r for r in prior if r["hero"] == h] for h in HEROES},
    }
    with ProcessPoolExecutor(n) as pool:
        for mode in ("rank", "gate"):
            f = BASE / f"split-{mode}.jsonl"
            jobs = [("full-" + mode, h, s) for s in TEST for h in HEROES]
            head = encode(dict(meta, mode=mode))
            if not f.exists():
                f.write_text(head + "\n")
            with f.open() as fp:
                if next(fp).strip() != head:
                    raise ValueError("settings changed")
                rows = list(map(json.loads, fp))
            with f.open("a") as fp:
                for row in pool.map(sample, jobs[len(rows) :]):
                    print(encode(row), file=fp, flush=True)
                    rows.append(row)
            if [("full-" + mode, r["hero"], r["opening"]) for r in rows] != jobs:
                raise ValueError("wrong pairing")
            data[mode] = {h: [r for r in rows if r["hero"] == h] for h in HEROES}
            out["files"][mode] = digest(f)
            print(
                mode,
                [sum(x["act1"] for x in data[mode][h]) for h in HEROES],
                flush=True,
            )
    for h in HEROES:
        out["results"][h] = {}
        for mode, group in data.items():
            runs = group[h]
            choices = [offer[ix][0] for r in runs for _, _, offer, ix, _ in r["picks"]]
            out["results"][h][mode] = {
                **{
                    k: sum(x[k] for x in runs)
                    for k in ("won", "high", "act1", "act2", "cap")
                },
                "joy": mean(r["complete_j"] for r in runs),
                "menus": len(choices),
                "skip": choices.count(18),
                "taken": choices.count(17),
                "other": sum(x not in (17, 18) for x in choices),
                "paired": {
                    k: difference(runs, v[h]) for k, v in data.items() if k != mode
                },
            }
    Path("results/graph68-split.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
