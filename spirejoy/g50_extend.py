"""Restore a complete self-play prefix and resample both towers after the boundary."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g39_build import WORK, one
from g49_bank import actor, summary
from g50_bank import BASE, CFG, digest_bytes, path, stamp, tasks
from g50_search import patch
from v8_collect import digest

BIN = WORK / "target/release/examples/restart50"
TRIALS = 6


def build():
    target = WORK / "examples/restart50.rs"
    src = patch(target.with_name("scratch39.rs").read_text())
    src = one(
        src,
        "        let mut plan50=",
        r"""
        let prefix:Vec<usize>=serde_json::from_str(&std::env::var("SPIRE_PATH50").unwrap()).unwrap();
        let mut tape=vec![];
        let mut plan50=""",
    )
    src = one(
        src,
        "                    let c=if row.is_combat && cfg50[0]>0{",
        r"""
                    let c=if writer.count<prefix.len(){
                        let chosen=prefix[writer.count];
                        assert!(chosen<z.len());
                        chosen
                    }else if row.is_combat && cfg50[0]>0{""",
    )
    src = one(
        src,
        '                    if std::env::var_os("SPIRE_ROUTES47").is_some(){',
        r"""
                    tape.push(c);
                    if std::env::var_os("SPIRE_ROUTES47").is_some(){""",
    )
    src = one(
        src,
        'result["probes50"]=json!(probes50);',
        'assert!(tape.starts_with(&prefix)); result["tape"]=json!(tape); result["probes50"]=json!(probes50);',
    )
    target.write_text(src)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "restart50",
            "--offline",
            "--locked",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )


def roots():
    folder = BASE / "train"
    if json.loads((folder / "source.json").read_text()) != stamp() or json.loads(
        (folder / "complete.json").read_text()
    ) != {str(path(t)): digest(path(t)) for t in tasks("train")}:
        raise ValueError("incorrect bank")
    for task in tasks("train"):
        row = json.loads(path(task).read_text())
        if (
            row["result"]["acts"]
            and not row["summary"][-1]
            and any(x[2] == 2 for x in row["plans"])
        ):
            yield row


def rollout(r, prefix, stream=None):
    cmd, env = actor(r["hero"], r["opening"], "cal", "-", BIN)
    env.update(SPIRE_PROPOSE50=CFG, SPIRE_PATH50=encode(prefix))
    if stream is not None:
        env["SPIRE_STREAM"] = str(stream)
    return json.loads(subprocess.check_output(cmd, env=env, timeout=180))


def prefix_log(g, act):
    return {k: b for k, b in g["bosses"].items() if b["act"] < act}


def course(r):
    p = BASE / "retry" / f"{r['hero']}-{r['opening']}.json"
    if p.exists():
        return json.loads(p.read_text())
    source = rollout(r, r["tape"])
    if digest_bytes(source) != r["log"]:
        raise ValueError("unmatched source")
    trials = []
    best = source
    for act in (2, 3):
        if best["won"] or not any(b["act"] == act for b in best["bosses"].values()):
            break
        origin = best
        plans = r["plans"] if origin is source else origin["probes50"]
        start = next((x[0] for x in plans if x[2] == act), None)
        if start is None:
            break
        prefix = origin["tape"][:start]
        for i in range(TRIALS if act == 2 else 3 * TRIALS):
            stream = 50137 + act * 100 + i
            g = rollout(r, prefix, stream)
            if prefix_log(g, act) != prefix_log(origin, act):
                raise ValueError("combat prefix changed")
            trials.append(
                [
                    act,
                    start,
                    stream,
                    g["floor"],
                    int(g["won"]),
                    int("cap" in g),
                    sum(int(b["cleared"]) for b in g["bosses"].values()),
                ]
            )
            if "cap" not in g and rank(g) > rank(best):
                best = g
    data = {
        "opening": r["opening"],
        "hero": r["hero"],
        "summary": summary(best),
        "tape": best["tape"],
        "log": digest_bytes(best),
        "trials": trials,
        "changed": best is not source,
    }
    tmp = p.with_suffix(".tmp")
    tmp.write_text(encode(data))
    tmp.replace(p)
    return data


def rank(g):
    return (
        g["won"],
        sum(int(v["cleared"] and v["room"] == "boss") for v in g["bosses"].values()),
        sum(int(v["cleared"]) for v in g["bosses"].values()),
        g["floor"],
    )


def run(workers):
    directory = BASE / "retry"
    directory.mkdir(exist_ok=True, parents=True)
    mark = directory / "source.json"
    signature = {
        "source": digest(Path(__file__)),
        "bin": digest(BIN),
        "train": digest(BASE / "train/complete.json"),
    }
    if mark.exists() and json.loads(mark.read_text()) != signature:
        raise ValueError("restart changed")
    todo = list(roots())
    mark.write_text(encode(signature))
    manifest = {}
    with ThreadPoolExecutor(workers) as pool:
        for j, r in enumerate(pool.map(course, todo), 1):
            key = directory / f"{r['hero']}-{r['opening']}.json"
            manifest[str(key)] = digest(key)
            if j % 20 == 0 or r["summary"][0] > 31:
                print(
                    j,
                    len(todo),
                    r["hero"],
                    r["opening"],
                    r["summary"][:2],
                    len(r["trials"]),
                    flush=True,
                )
    (directory / "complete.json").write_text(encode(manifest))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(int(sys.argv[1]))
