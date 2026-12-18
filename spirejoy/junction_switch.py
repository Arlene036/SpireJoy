"""After fitting, replay all choices where the two matched fork arms disagree.

The decision is the sole intervention. Take every eligible menu, regardless of
floor, hero, offered cards or outcome, on fixed greedy trajectories from each
of the no-fork actors. Group menus from the same start in the interpretation.
"""

import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from horizon_collect import BINARY, WORK
from junction_collect import ROOT
from junction_trial import POLICIES, weights
from junction_trial import verify as panel
from pulse_reward import Pulse
from switch_review import display_menu
from v9_collect import ROLES, digest, read
from v9_data import decode
from weave_capture import save
from weave_forks import SAMPLE, SOURCE, verify
from weave_review import outcome, screens

EXAMPLE = WORK / "target/release/examples/junction_menu"
HOSTS = ("binary", "weave")


def build():
    base = WORK / "examples/horizon.rs"
    if digest(base) != SOURCE:
        raise ValueError("changed simulator harness")
    text = base.read_text()
    for a, b in [
        (
            'args.len() == 8 && args[5] == "sweep"',
            'args.len() == 8 && matches!(args[5].as_str(),"eval"|"sweep")',
        ),
        ('"sweep" => 0..1,', '"sweep" | "eval" => 0..1,'),
    ]:
        if text.count(a) != 1:
            raise ValueError("unexpected harness version")
        text = text.replace(a, b)
    src = WORK / "examples/junction_menu.rs"
    src.write_text(text)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", src], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--example",
            "junction_menu",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def inputs():
    for host in HOSTS:
        loc, files = panel(host)
        if json.loads((screens(host) / "config.json").read_text()) != [
            "panel",
            *map(digest, [BINARY, *files]),
            list(SAMPLE),
        ]:
            raise ValueError("wrong saved screens")
        for role in ROLES:
            for s in SAMPLE:
                name = f"{role}-{s}.gz"
                (natural,) = read(loc / name)
                (screen,) = read(screens(host) / name)
                if any(
                    natural[k] != screen[k]
                    for k in natural
                    if k not in ("picks", "end")
                ):
                    raise ValueError("panel state differs")
                rows = decode((screens(host) / name).with_suffix(".bin"))
                for j, (pick, actual, x) in enumerate(
                    zip(natural["picks"], screen["picks"], rows, strict=True)
                ):
                    if not (
                        pick[:4] == actual[:4]
                        and j == actual[-1] == x["index"]
                        and x["dtype"] == 10
                        and x["a"] == pick[3]
                        and len(pick[2]) == x["n_classes"]
                    ):
                        raise ValueError("wrong menu")
                    if len(pick[2]) > 1:
                        yield (host, role, s, pick, x)


def replay(row, files):
    from v8_model import N

    (host, role, s, pick, x), by_model = row
    act, floor, offers, chosen, index = pick
    actor = files[host]
    name = f"{role}-{s}.gz"
    loc = ROOT / ("switch-" + host)
    p = loc / f"{role}-{s}-{index}.gz"
    if not p.exists():
        raw = subprocess.check_output(
            [
                EXAMPLE,
                *actor[:2],
                role,
                str(s),
                "eval",
                "-",
                str(index),
                "--draft",
                actor[2],
            ]
        )
        verify([json.loads(v) for v in raw.splitlines()], index=index)
        save(p, raw)
    games = read(p)
    (g,) = read(panel(host)[0] / name)
    if g != games[0] or verify(games, index=index) != pick:
        raise ValueError("natural prefix or suffix differs")
    cards, relics, opts = display_menu(x, N.C)
    if len(opts) != len(offers):
        raise ValueError("incomplete labels")
    return {
        "policy": host,
        "role": role,
        "slot": SAMPLE.index(s) + 1,
        "act": act,
        "floor": floor,
        "size": sum(cards.values()),
        "deck": list(cards.items()),
        "relics": relics,
        "options": opts,
        "chosen": chosen,
        "by_model": by_model,
        "results": [outcome(b, Pulse(role)) for b in games[1:]],
    }


def summarize(items):
    totals = Counter()
    for case in items:
        selected = case["by_model"]
        i, j = selected["victory"], selected["junction"]
        if i == j:
            raise ValueError("choices agree")
        a, b = [case["results"][t] for t in (i, j)]
        totals.update(
            menus=1,
            branches=len(case["results"]),
            victory_win=int(a["won"]),
            junction_win=int(b["won"]),
            victory_high=int(a["high"]),
            junction_high=int(b["high"]),
            gained_win=int(b["won"] and not a["won"]),
            lost_win=int(a["won"] and not b["won"]),
            both_win=int(a["won"] and b["won"]),
            gained_high_both=int(a["won"] and b["high"] and not a["high"]),
            lost_high_both=int(b["won"] and a["high"] and not b["high"]),
        )
    return dict(totals)


def conflicts(forecast, jobs=3):
    files = {k: weights(k) for k in HOSTS}
    for k in HOSTS:
        dest = ROOT / ("switch-" + k)
        dest.mkdir(parents=True, exist_ok=True)
        manifest = dest / "config.json"
        cfg = [digest(EXAMPLE), *map(digest, files[k]), list(SAMPLE)]
        if manifest.exists() and json.loads(manifest.read_text()) != cfg:
            raise ValueError("changed executor")
        manifest.write_text(json.dumps(cfg))
    raw = list(inputs())
    preds = forecast([v[-1] for v in raw], POLICIES)
    changed = []
    for j, row in enumerate(raw):
        choices = {k: int(np.argmax(z[j])) for k, z in preds.items()}
        if choices[row[0]] != row[3][3]:
            raise ValueError("cannot match original")
        if choices["victory"] != choices["junction"]:
            changed.append((row, choices))
    print("fixed paths", len(raw), "disagreements", len(changed), flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        cases = list(pool.map(lambda r: replay(r, files), changed))
    out = {"harness": digest(EXAMPLE), "combined": summarize(cases)}
    for k in HOSTS:
        out[k] = {}
        for role in ROLES:
            subset = [c for c in cases if (c["policy"], c["role"]) == (k, role)]
            out[k][role] = {
                "examined": sum(x[:2] == (k, role) for x in raw),
                "starts_changed": len({c["slot"] for c in subset}),
                **summarize(subset),
            }
    return out, cases


if __name__ == "__main__":
    build()
