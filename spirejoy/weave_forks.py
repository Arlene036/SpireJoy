"""Post-fit assay. Visit every option at the first optional card menu in act III.

Keep the natural trajectory and the selected child's suffix as parity controls.
No menu or continuation is available during policy inference or optimization.
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from horizon_collect import WORK
from v9_collect import ROLES, digest, read
from weave_capture import ROOT, save
from weave_trial import DEV, weights

EXAMPLE = WORK / "target/release/examples/weave_menu"
SOURCE = "e1fb3b038a493f4f5bc31dd864949030d042707f0edf395e9759f85c5b7bb0f2"
SAMPLE = DEV[:16]


def build():
    base = WORK / "examples/horizon.rs"
    if digest(base) != SOURCE:
        raise ValueError("unexpected simulator harness")
    text = base.read_text()
    for a, b in [
        (
            "if path.first.is_none() && take {",
            """let optional = row.cls_kind.iter().filter(|&&kind|kind==18).count()==1 && row.cls_kind.iter().all(|&kind|kind==17 || kind==18);
        let take=if mode=="eval" { d.act==3 && roots.is_empty() && optional && z.len()>1 } else {take};
        if path.first.is_none() && take {""",
        ),
        ('"sweep" => 0..1,', '"sweep" | "eval" => 0..1,'),
    ]:
        if text.count(a) != 1:
            raise ValueError("wrong insertion site")
        text = text.replace(a, b)
    path = WORK / "examples/weave_menu.rs"
    path.write_text(text)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "weave_menu",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def menu(game):
    return next(
        (
            p
            for p in game["picks"]
            if p[0] == 3
            and len(p[2]) > 1
            and sum(k == 18 for k, _ in p[2]) == 1
            and all(k in (17, 18) for k, _ in p[2])
        ),
        None,
    )


def verify(games, *, index=None):
    g, *branches = games
    p = menu(g)
    if index is not None:
        (p,) = [x for x in g["picks"] if x[-1] == index]
    if p is None:
        if branches:
            raise ValueError("unexpected fork")
        return None
    _, _, options, chosen, index = p
    if len(branches) != len(options) or any(
        b["fork"] != [index, p[0], 0, i, len(options)] for i, b in enumerate(branches)
    ):
        raise ValueError("missing option")
    child = branches[chosen]
    if not (
        all(child[k] == g[k] for k in ("deck", "floor", "won", "bosses"))
        and child["end"] - child["start"] == g["end"] - index - 1
        and [[*r[:4], r[4] - child["start"]] for r in child["picks"]]
        == [[*r[:4], r[4] - index - 1] for r in g["picks"] if r[4] > index]
        and (
            not child["suffix"]
            or child["suffix"] == g["suffix"][-len(child["suffix"]) :]
        )
    ):
        raise ValueError("natural action did not reproduce suffix")
    return p


def folder(tag):
    return ROOT / ("menu-" + tag)


def identity(files):
    return {
        "example": digest(EXAMPLE),
        "actors": list(map(digest, files)),
        "panel": list(SAMPLE),
    }


def collect(tag, jobs):
    files = weights(tag)
    dest = folder(tag)
    dest.mkdir(parents=True, exist_ok=True)
    config = dest / "config.json"
    info = identity(files)
    if config.exists() and json.loads(config.read_text()) != info:
        raise ValueError("different experiment")
    config.write_text(json.dumps(info))

    def one(item):
        role, s = item
        log = dest / f"{role}-{s}.gz"
        if not log.exists():
            raw = subprocess.check_output(
                [EXAMPLE, *files[:2], role, str(s), "eval", "-", "--draft", files[2]]
            )
            verify([json.loads(x) for x in raw.splitlines()])
            save(log, raw)
        games = read(log)
        verify(games)
        return len(games) - 1

    with ThreadPoolExecutor(jobs) as pool:
        n = 0
        for i, m in enumerate(
            pool.map(one, [(r, s) for s in SAMPLE for r in ROLES]), 1
        ):
            n += m
            if i % 4 == 0:
                print(tag, i, n, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag", choices=("binary", "weave"))
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.build:
        build()
    collect(args.tag, args.jobs)
