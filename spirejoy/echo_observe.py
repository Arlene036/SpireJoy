"""Passive per-event attribution for an isolated judge. No changes to input tokens."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from horizon_collect import WORK
from rise_replay import CAPTURE, actions, jobs
from v9_collect import digest, read

ROOT = CAPTURE.parent.parent / "echo"
BINARY = WORK / "target/release/examples/echo"
BASE = "d453c47f306901a6aab514f03068ff6de1a73959cafbeef04151f0b0b13e3693"


def build():
    source = WORK / "examples/rise.rs"
    if not source.exists() or digest(source) != BASE:
        raise ValueError(
            "first build the pinned observation harness with rise_capture.py --build"
        )
    text = source.read_text()
    for old, new in [
        (
            "let detail = match event",
            "let mut flash_owner = Value::Null;\nlet detail = match event",
        ),
        (
            "if DETAIL.get() {",
            """if let E::PowerFlashed { creature, .. } = e {
            flash_owner = owner(creature);
        }
        if DETAIL.get() {""",
        ),
        (
            "s.player_power_amount(sts2_core::PowerKind::Strength)",
            """s.player_power_amount(sts2_core::PowerKind::Strength),
            [flash_owner, s.player.sly_this_combat.iter().map(|u|u.0.get()).collect::<Vec<_>>() ]""",
        ),
        ('"strength":[]', '"strength":[],"observed":[]'),
        (
            "let point = e.as_array_mut()",
            """let extra = e.as_array_mut().unwrap().pop().unwrap();
             self.fights.get_mut(&i).unwrap()["observed"].as_array_mut().unwrap().push(extra);
             let point = e.as_array_mut()""",
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError(old)
        text = text.replace(old, new)
    dest = WORK / "examples/echo.rs"
    dest.write_text(text)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", dest], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--example",
            "echo",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def sequences(archive, rows, choices, branched):
    for g in rows:
        prefix = []
        if branched:
            root, _, _, action, width = g["fork"]
            if root >= archive[0]["end"] or width != 4 or not 0 <= action < width:
                raise ValueError("invalid fork")
            prefix = choices[:root] + [action]
        yield prefix + choices[g["start"] : g["end"]]


def validate_game(g, recovered, points):
    expected = {k: g[k] for k in ("deck", "won", "bosses")}
    standard = {}
    for k, b in recovered["bosses"].items():
        if len(b["observed"]) != len(b["events"]):
            raise ValueError("misaligned events")
        standard[k] = {key: value for key, value in b.items() if key != "observed"}
    for k, b in expected["bosses"].items():
        for _, (*_, a) in b["events"]:
            w = {"hit": 5, "play": 5, "finish": 3, "flash": 2, "power": 4}.get(a[0])
            if w:
                del a[w:]
        b.update(points[k])
    if {**recovered, "bosses": standard} != expected:
        raise ValueError("observer drift")


def replay(job):
    split, src, n = job
    role, seed = src.stem.split("-")
    target = ROOT / "capture" / split / src.name
    prev = CAPTURE / split / src.name
    signature = [digest(src), digest(BINARY), digest(prev), n]
    if target.exists():
        data = read(target)
        if data[0] != signature or len(data) != 1 + (n or 1):
            raise ValueError("replay input changed")
        return len(data) - 1
    archive = read(src)
    rows = archive[1 : n + 1] if n else [archive[0]]
    choices = actions(src.with_suffix(".bin"), rows[-1]["end"])
    request = "".join(
        json.dumps(a) + "\n" for a in sequences(archive, rows, choices, n)
    )
    output = subprocess.check_output(
        [BINARY, "replay", role, seed], input=request, text=True
    )
    _, *snapshots = read(prev)
    records = [json.dumps(signature)]
    for g, line, p in zip(rows, output.splitlines(), snapshots, strict=True):
        validate_game(g, json.loads(line), p)
        records.append(line)
    target.parent.mkdir(exist_ok=True, parents=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(
        gzip.compress(("\n".join(records) + "\n").encode(), compresslevel=2, mtime=0)
    )
    tmp.replace(target)
    return len(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    if args.build:
        build()
    else:
        total = 0
        with ThreadPoolExecutor(args.jobs) as pool:
            for ix, n in enumerate(pool.map(replay, jobs())):
                total += n
                if ix % 25 == 0:
                    print(ix, total, flush=True)
        if total != 2272:
            raise ValueError("missing episodes")
        print("verified", total)
