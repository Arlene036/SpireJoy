"""All-option continuation diagnostic. No rollout or result here enters fitting."""

import argparse
import json
import subprocess
from collections import Counter, defaultdict

from axis_rollout import OPENINGS
from axis_rollout import actors as prefix
from joy15_probe import replace
from joy16_eval import actors
from joy16_observe import BUILD, ROOT
from joy16_replay import strip
from joyrm.joy16 import Joy16RewardModel
from joyrm.wake import thin
from junction_collect import OUT as BANK
from junction_data import write
from mesh_observe import strip as old
from pulse_reward import Pulse
from v9_collect import collect, digest, read

EXE = BUILD / "target/release/examples/continuation"
ARMS = ("binary", "joy16")


def compile_probe():
    src = (BUILD / "examples/origin.rs").read_text()
    src = replace(
        src,
        [
            (
                "let mut seen = 0u64;",
                "let mut seen = 0u64; let mut phase=path.rng ^ 0xa27d87b6ca14233;",
            ),
            (
                "let (row, z, h) = self.policy(&d, &path.env, &mut path.cache);",
                """let (row, mut z, h) = self.policy(&d, &path.env, &mut path.cache);
                let rate = if d.dtype == dt::CARD_REWARD { 2.5f32 }
                else if row.is_combat && next(&mut phase).is_multiple_of(128) { 5.0f32 }
                else { 1.0f32 };
                for v in &mut z { *v /= rate; }""",
            ),
            (
                '"moves" => "eval",',
                '"moves" => "eval", "sweep" => { DETAIL.set(true); "sweep" },',
            ),
            (
                '"sweep" => 0..1,',
                '"sweep" => { for _ in 0..12 {next(&mut streams);} 12..13 },',
            ),
        ],
    )
    out = BUILD / "examples/continuation.rs"
    out.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", out], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--offline",
            "--locked",
            "--example",
            "continuation",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def plan():
    # Pick the first two menus in each act and role in the fixed uniform
    # training schedule. The schedule is independent of card names/results.
    roots = json.loads((BANK / "roots.json").read_text())
    cells = Counter()
    chosen = {}
    for key, idx in sorted(roots.items()):
        game = read(BANK / (key + ".gz"))[0]
        (pick,) = [r for r in game["picks"] if r[-1] == idx]
        if [kind for kind, _ in pick[2]] != [17, 17, 17, 18]:
            raise ValueError("different action space")
        cell = key.split("-")[0], pick[0]
        if cells[cell] < 2:
            chosen[key] = idx
            cells[cell] += 1
    if len(chosen) != 12 or len(cells) != 6:
        raise ValueError("missing role or act")
    return chosen


def run(jobs):
    b, c, d = prefix("binary")
    roots = plan()
    for label in ARMS:
        collect(
            ROOT / ("suffix-" + label),
            [b, c],
            OPENINGS,
            "sweep",
            jobs,
            roots=roots,
            actor=EXE,
            sparse=True,
            draft=d,
            after=actors(label),
        )
    return summarize(roots)


def summarize(roots):
    for label in ARMS:
        out = ROOT / ("suffix-" + label)
        files = [EXE, *prefix("binary"), *actors(label)]
        if (
            json.loads((out / "config.json").read_text())
            != ["sweep", *map(digest, files), list(OPENINGS)]
            or json.loads((out / "roots.json").read_text()) != roots
            or {f.stem for f in out.glob("*.gz")} != roots.keys()
        ):
            raise ValueError("different schedule or policy")
    judge = Joy16RewardModel()
    result = defaultdict(Counter)
    for key, idx in roots.items():
        h = key.split("-")[0]
        pulse = Pulse(h)
        reference = read(BANK / (key + ".gz"))[0]
        a = next(r[0] for r in reference["picks"] if r[-1] == idx)
        arms = []
        for label in ARMS:
            main, *paths = read(ROOT / ("suffix-" + label) / (key + ".gz"))
            if any(
                reference[k] != main[k]
                for k in ("picks", "won", "deck", "floor", "end")
            ):
                raise ValueError("changed prefix")
            if [g["fork"] for g in paths] != [[idx, a, 12, i, 4] for i in range(4)]:
                raise ValueError("incomplete action coverage")
            arms.append((main, paths))
        if arms[0][0] != arms[1][0]:
            raise ValueError("different parent trajectory")
        tally = result[h]
        tally["menus"] += 1
        totals = {k: [] for k in ARMS}
        for x, y in zip(arms[0][1], arms[1][1], strict=True):
            tally.update(
                options=1,
                winner_changed=x["won"] != y["won"],
                different_deck=sorted(x["deck"]) != sorted(y["deck"]),
                different_later_picks=[p[:4] for p in x["picks"]]
                != [p[:4] for p in y["picks"]],
            )
            for label, g in zip(ARMS, (x, y), strict=True):
                score = judge.evaluate(g)["reward"]
                totals[label].append(score)
                high = (
                    g["won"]
                    and pulse.target(thin(old(strip(g)))) >= pulse.reference["cut"]
                )
                tally[label + "_win"] += int(g["won"])
                tally[label + "_high"] += int(high)
                tally[label + "_payment"] += score
        picks = [{i for i, x in enumerate(v) if x == max(v)} for v in totals.values()]
        tally["disjoint_best"] += int(not (picks[0] & picks[1]))
    write(
        ROOT / "suffix.json",
        {
            "summary": result,
            "program": digest(EXE),
            "weights": {k: list(map(digest, actors(k))) for k in ARMS},
        },
    )
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--build", action="store_true")
    a = cli.parse_args()
    if a.build:
        compile_probe()
    run(a.jobs)
