"""Matched final-battle diagnostic, reusing training contexts with new policy streams."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import encode
from g39_build import WORK, one
from g53_play import settings
from g53_screen import execute
from g54_late import key, level_data
from g54_play import stamp
from g54_prefix import BASE
from g54_roll import record
from g54_runner import patch as parent
from v8_collect import digest

BIN = WORK / "target/release/examples/tails54"
MODES = {"dual": None, "one": "short", "guided": "long", "full": "mixed"}


def build():
    p = WORK / "examples/tails54.rs"
    s = parent(p.with_name("scratch39.rs").read_text())
    p.write_text(
        one(
            s,
            "                    if !row.is_combat || d.dtype == dt::CARD_REWARD {",
            r"""
                    if row.is_combat && cursor54==schedule54.len(){
                        thread_local!{
                            static LAST54:Option<E2eNet>=std::env::var_os("SPIRE_LAST54").map(|p|E2eNet::from_bytes(&std::fs::read(p).unwrap()).unwrap());
                        }
                        LAST54.with(|net|{
                            if let Some(actor)=net{
                                let temperature=std::env::var("SPIRE_TEMP47").unwrap().parse::<f32>().unwrap();
                                z=actor.forward_row(&row).unwrap().0;
                                for x in &mut z{*x/=temperature;}
                            }
                        });
                    }
                    if !row.is_combat || d.dtype == dt::CARD_REWARD {""",
        )
    )
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "tails54",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )


def suffix(t):
    i, (h, s, proof, plan, _v, idx), j = t
    out = {}
    for k, m in MODES.items():
        c, e = settings("team", h, s, False)
        c[0] = BIN
        e.update(
            SPIRE_TRAIL54="1", SPIRE_SCHEDULE54=encode([*plan, [idx, 7000 + j, 50]])
        )
        if m:
            e["SPIRE_LAST54"] = str(BASE / m / "combat.e2ew")
        g = json.loads(execute(c, e).stdout)
        if key(g, idx) != proof or "cap" in g:
            raise ValueError("altered prefix or capped tail")
        out[k] = [record(g), [x[1] for x in g["trace54"][idx:]]]
    return [i, h, s, j, out]


def main(n):
    data = level_data(2)
    src = {k: stamp(k)["training"] for k in ("single", "guided", "full")}
    tasks = [(i, row, j) for i, row in enumerate(data["states"]) for j in range(4)]
    result = []
    with ProcessPoolExecutor(n) as pool:
        for i, r in enumerate(pool.map(suffix, tasks), 1):
            result.append(r)
            if i % 16 == 0 or i == len(tasks):
                print(
                    i,
                    {k: sum(x[-1][k][0][1] for x in result) for k in MODES},
                    flush=True,
                )
    (BASE / "tails.json").write_text(
        encode(
            {
                "source": src,
                "runner": digest(BIN),
                "code": digest(Path(__file__)),
                "rows": result,
            }
        )
    )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        main(int(sys.argv[1]))
