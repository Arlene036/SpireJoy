"""Diagnostic only. Replay every legal class at the first observed play window
of each singleton pick in each final boss. Each experiment changes one decision.
"""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from g18_cases import AUDIT, BUILD, MARKER, SOURCE, replace
from g18_run import ACTORS, FOLDER, OUT, read, weights, write
from joyrm.joy17 import Joy17RewardModel
from pulse_reward import Pulse
from v2_blind import name

EXE = BUILD / "target/release/examples/decision18"
EXAMPLE = SOURCE.with_name("decision18.rs")
INJECT = r"""
let mut c=c;
if path.history.current.is_some() && d.dtype == dt::COMBAT_TURN
  && std::env::var("ONE_ROW").ok()==Some(d.row.to_string()){
    c=std::env::var("ONE_ACTION").unwrap().parse().unwrap();
    assert!(c < z.len());
}
"""


def build():
    src = AUDIT.replace("actions,z,c]", "actions,z,c,d.row]")
    EXAMPLE.write_text(replace(SOURCE.read_text(), [(MARKER, MARKER + INJECT + src)]))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", EXAMPLE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "decision18",
            "--offline",
            "--locked",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def replay(h, s, row=-1, act=-1):
    a, b, d = weights(ACTORS["guide"])
    out = subprocess.run(
        [EXE, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        capture_output=True,
        check=True,
        env=dict(
            os.environ,
            SPIRE_RELATION=str(FOLDER / "guide" / "relation.json"),
            VECLIB_MAXIMUM_THREADS="1",
            ONE_ROW=str(row),
            ONE_ACTION=str(act),
        ),
    )
    return json.loads(out.stdout), [
        json.loads(line[8:])
        for line in out.stderr.decode().splitlines()
        if line.startswith("legal18 ")
    ]


def evaluate(job):
    h, s, rows, j, k, ids, card = job
    key, t, hand, actions, z, c, row = rows[j]
    g, log = replay(h, s, row, k)
    if log[:j] != rows[:j] or log[j] != [key, t, hand, actions, z, k, row]:
        raise ValueError("changed decision prefix")
    if c == k and g != read(FOLDER / "guide" / f"{h}-{s}.gz")[0]:
        raise ValueError("factual decision replay drift")
    g.pop("kg")
    q = Joy17RewardModel().evaluate(g)
    pulse = Pulse(h)
    boss = g["bosses"][str(key)]
    acts = [a for _, (_, _, _, a) in boss["events"] if a[0] == "play"]
    plays = sum(a[1] in ids and name(a[2]) == card for a in acts)
    target = any(i in ids and m == k for i, m in actions)
    if target and not plays:
        raise ValueError("intervention failed to play selected card")
    return {
        "index": k,
        "baseline": c == k,
        "target": target,
        "plays": plays,
        "won": g["won"],
        "high": bool(g["won"] and pulse.target(g) >= pulse.reference["cut"]),
        "reward": q["reward"],
        "turns": boss["turns"],
        "auto": sum(bool(a[3]) for a in acts),
        "discards": sum(a[0] == "discard" for _, (_, _, _, a) in boss["events"]),
    }


def main():
    records = []
    with ThreadPoolExecutor(2) as pool:
        for game in json.loads((OUT / "cases.json").read_text()):
            h, s, card = game["hero"], game["seed"], game["card"]
            g, rows = replay(h, s)
            if g != read(FOLDER / "guide" / f"{h}-{s}.gz")[0]:
                raise ValueError("unmodified replay diverged")
            for key, boss in sorted(g["bosses"].items(), key=lambda p: int(p[0])):
                start, n = boss["original"]
                ids = {
                    a[1]
                    for _, (_, _, _, a) in boss["events"]
                    if a[0] == "draw"
                    and name(a[2]) == card
                    and start <= a[1] < start + n
                }
                j = next(
                    (
                        i
                        for i, r in enumerate(rows)
                        if r[0] == int(key) and any(v in ids for v, _ in r[3])
                    ),
                    None,
                )
                if j is None:
                    continue
                t, z = rows[j][1], rows[j][4]
                arms = list(
                    pool.map(
                        evaluate, [(h, s, rows, j, k, ids, card) for k in range(len(z))]
                    )
                )
                records.append({"card": card, "boss": key, "turn": t, "arms": arms})
                print(
                    card,
                    key,
                    t,
                    len(z),
                    sum(r["won"] for r in arms),
                    [r for r in arms if r["baseline"] or r["target"]],
                    flush=True,
                )
    write(OUT / "playtest.json", records)


if __name__ == "__main__":
    build()
    main()
