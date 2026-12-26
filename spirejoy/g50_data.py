"""Validated paired continuation records. Keep only the post-handoff rows."""

import json
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode
from g49_bank import actor, summary
from g49_data import labels
from g50_bank import BASE, digest_bytes
from g50_branch import BIN
from g50_extend import roots
from v8_collect import digest
from v9_data import decode

OUT = BASE / "fork"


def jobs():
    files = [BASE / "retry" / f"{r['hero']}-{r['opening']}.json" for r in roots()]
    if json.loads((BASE / "retry/complete.json").read_text()) != {
        str(f): digest(f) for f in files
    }:
        raise ValueError("incomplete cohort")
    return files


def signature():
    return {
        "data": digest(BASE / "retry/complete.json"),
        "trainer": digest(BIN),
        "source": {
            p: digest(Path(p))
            for p in (
                "g50_branch.py",
                "g50_data.py",
                "g49_data.py",
                "g50_extend.py",
                "joyrm/settled30.py",
                "v9_score.py",
            )
        },
    }


def visit(src):
    r = json.loads(src.read_text())
    dst = OUT / src.name
    z = dst.with_suffix(".z")
    if dst.exists():
        old = json.loads(dst.read_text())
        if old["parent"] != digest(src) or old["digest"] != digest(z):
            raise ValueError("inputs changed")
        return len(old["menus"])
    with TemporaryDirectory(dir=OUT) as tmp:
        raw = Path(tmp) / "rows"
        cmd, env = actor(r["hero"], r["opening"], "sweep", raw, BIN)
        env.update(SPIRE_GROUP48="0", SPIRE_PATH50=encode(r["tape"]))
        g, *forks = map(
            json.loads, subprocess.check_output(cmd, env=env, timeout=300).splitlines()
        )
        if (
            digest_bytes(g) != r["log"]
            or summary(g) != r["summary"]
            or g["end"] != len(r["tape"])
        ):
            raise ValueError("failed to replay actual branch")
        table = labels(g, forks, decode(raw))
        if any(v["act"] == 1 for v in table.values()):
            raise ValueError("conditioned on survival")
        z.write_bytes(zlib.compress(raw.read_bytes(), 1))
        meta = {
            "parent": digest(src),
            "digest": digest(z),
            "menus": table,
            "hero": r["hero"],
            "opening": r["opening"],
        }
        f = Path(tmp) / "m"
        f.write_text(encode(meta))
        f.replace(dst)
    return len(table)


def run(workers):
    OUT.mkdir(exist_ok=True, parents=True)
    src = OUT / "source.json"
    s = signature()
    if src.exists() and json.loads(src.read_text()) != s:
        raise ValueError("changed fork data")
    src.write_text(encode(s))
    files = jobs()
    with ProcessPoolExecutor(workers) as pool:
        n = 0
        for i, k in enumerate(pool.map(visit, files), 1):
            n += k
            if i % 20 == 0 or i == len(files):
                print(i, len(files), n, flush=True)
    if s != signature():
        raise ValueError("changed suffix generation")
    (OUT / "complete.json").write_text(
        encode({f.name: digest(OUT / f.name) for f in files})
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
