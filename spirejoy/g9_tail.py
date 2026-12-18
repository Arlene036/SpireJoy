"""Re-record both policy streams downstream of the earliest added root in each run."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from g7_build import WORK, replace
from g9_collect import (
    BASE,
    DATA,
    HIGH,
    OUT,
    ROOT,
    SIM,
    digest,
    read,
    verify,
    weights,
    write,
)

CACHE = OUT / "replay"
EXE = SIM.with_name("tail9")


def compile_tail():
    src = (WORK / "examples/cover9.rs").read_text()
    src = replace(
        src,
        [
            (
                "if let Some(mut f) = writer.rows.take() {\n        f.flush()?;\n    }",
                "// Record only the rows after each forced choice.\nwriter.rows = Some(io::BufWriter::new(File::create(&args[6])?));",
            ),
            (
                'let save_moves = mode == "moves" || mode == "trace-cal";',
                'let save_moves = mode == "moves";',
            ),
            (
                "let mut budget = if natural { [128usize; 2] } else { [4; 2] };",
                "let mut budget = [12usize; 2];",
            ),
            (
                "} else if !natural || dtype != dt::CARD_REWARD {",
                "} else if dtype != dt::CARD_REWARD {",
            ),
            (
                "fn finish(&mut self, natural: bool)",
                "fn finish(&mut self, _natural: bool)",
            ),
            (
                "// These runs never write any learner rows.",
                "// Both matched suffixes now write learner rows.",
            ),
        ],
    )
    p = WORK / "examples/tail9.rs"
    p.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", p], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "tail9",
            "--offline",
            "--locked",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def record(job):
    k, indices = job
    h, s = k.split("-")
    f = CACHE / (k + ".bin")
    if f.exists():
        if digest(f) != json.loads(f.with_suffix(".json").read_text())["digest"]:
            raise ValueError("cache mismatch")
        return
    a, b, d = weights(HIGH)
    pending = f.with_suffix(".pending")
    raw = subprocess.check_output(
        [EXE, a, b, h, s, "trace-cal", pending, "--draft", d],
        env=dict(
            os.environ,
            SPIRE_RELATION=str(ROOT / HIGH / "relation.json"),
            SPIRE_ROOTS=json.dumps(indices[:1]),
        ),
    )
    g, *branches = map(json.loads, raw.splitlines())
    if g != read(BASE / (k + ".gz"))[0]:
        raise ValueError("factual mismatch")
    verify(g, branches)
    if branches[0]["fork"][0] != indices[0]:
        raise ValueError("incorrect intervention")
    save = {
        "digest": digest(pending),
        "output": digest_json(branches),
        "sim": digest(EXE),
    }
    write(f.with_suffix(".json"), save)
    pending.replace(f)
    print(k, len(branches), flush=True)


def digest_json(branches):
    from hashlib import sha256

    return sha256(json.dumps(branches, sort_keys=True).encode()).hexdigest()


def verify_record(k):
    f = CACHE / (k + ".bin")
    info = json.loads(f.with_suffix(".json").read_text())
    rows = read(DATA / (k + ".gz"))
    first = [b for b in rows if b["fork"][0] == rows[0]["fork"][0]]
    if info != {"digest": digest(f), "output": digest_json(first), "sim": digest(EXE)}:
        raise ValueError(("replay and suffixes differ", k))
    return first


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    compile_tail()
    roots = json.loads((OUT / "lock.json").read_text())["roots"]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(record, roots.items()))
