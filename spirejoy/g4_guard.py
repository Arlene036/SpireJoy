"""Preserve the simulator's decision cap as a separate outcome. Never score it as a win."""

import gzip
import json
import os
import subprocess

from kg_build import BUILD, CHECKED, replace
from kg_run import check, digest, inspect, weights, write

GUARD = CHECKED.with_name("g4guard")


def build():
    src = (BUILD / "examples/checked.rs").read_text()
    src = replace(
        src,
        [
            ('"won" | "lost"), "{:?}"', '"won" | "lost" | "capped"), "{:?}"'),
            (
                'return Ok(\n                        json!({"won":t.outcome=="won"',
                'let mut result=json!({"won":t.outcome=="won"',
            ),
            (
                '"counts":counts}),\n                    );',
                """"counts":counts});
                    if t.outcome=="capped" {
                        result["cap"]=json!([t.cap,t.steps,t.rows]);
                    }
                    return Ok(result);""",
            ),
        ],
    )
    f = BUILD / "examples/g4guard.rs"
    f.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", f], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--offline",
            "--locked",
            "--example",
            "g4guard",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def check_cap(label, h, s):
    path = check(label, 0, False) / f"{h}-{s}.gz"
    a, b, d = weights(label)
    raw = subprocess.check_output(
        [GUARD, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_K="0"),
    )
    g = json.loads(raw)
    inspect(g, 0, False)
    if not g.get("cap") or g["won"]:
        raise ValueError("not capped")
    print(label, h, g["cap"], g["floor"], g["counts"], flush=True)
    write(
        path.with_suffix(".cap.json"),
        {"sim": digest(GUARD), "cap": g["cap"], "floor": g["floor"]},
    )
    if path.exists():
        if gzip.decompress(path.read_bytes()) != raw:
            raise ValueError("changed cap")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(raw, mtime=0))
        tmp.replace(path)


if __name__ == "__main__":
    build()
    check_cap("edgewin", "Ironclad", 97360006)
