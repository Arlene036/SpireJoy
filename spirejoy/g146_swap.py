"""Post-hoc localization of the joint change on the same evaluation openings."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g146_play as play
from g26_eval import HEROES, encode
from g65_panel import paired
from g67_eval import replay
from v8_collect import digest

SWAPS = {"build": ("joint", "parent"), "combat": ("parent", "joint")}
FIELDS = ("act1", "act2", "won", "complete_j", "floor", "cap", "proxy")


def settings(k, h, s):
    build, battle = SWAPS.get(k, (k, k))
    a, e = play.settings(build, h, s)
    b, f = play.settings(battle, h, s)
    if any(e.get(x) != f.get(x) for x in e.keys() | f.keys() if x != "SPIRE_RELATION"):
        raise ValueError("unmatched configuration")
    if (
        a[1] != a[-1]
        or a[3:-1] != b[3:-1]
        or a[0] != b[0]
        or Path(a[2]).name != "combat.e2ew"
    ):
        raise ValueError("unexpected simulator interface")
    a[2] = b[2]
    return a, e


def pack(r):
    return {
        **{f: r[f] for f in FIELDS[:-1]},
        "proxy": int(r["won"] and r["complete_j"] >= 0.70),
        "trace": r["trace54"],
    }


def run(job):
    k, h, s = job
    actors = {**play.ARMS, **{x: play.ARMS[a] for x, (a, _) in SWAPS.items()}}
    return pack(replay((k, h, s), settings, actors))


def main(n):
    base = {
        k: {h: [pack(r) for r in rs] for h, rs in play.read(k).items()}
        for k in ("parent", "joint")
    }
    ref = [(k, h, i) for k in base for h in HEROES for i in (0, 249, 500, 999)]
    jobs = [(k, h, s) for s in play.TEST for h in HEROES for k in SWAPS]
    with ProcessPoolExecutor(n) as pool:
        for (k, h, i), out in zip(
            ref, pool.map(run, [(k, h, play.TEST[i]) for k, h, i in ref]), strict=True
        ):
            if base[k][h][i] != out:
                raise ValueError("actor drift")
        print("16 matched traces", flush=True)
        for k in SWAPS:
            base[k] = {h: [] for h in HEROES}
        for i, ((k, h, s), out) in enumerate(
            zip(jobs, pool.map(run, jobs, chunksize=4), strict=True), 1
        ):
            if play.TEST[len(base[k][h])] != s:
                raise ValueError("unpaired")
            base[k][h].append(out)
            if i % 400 == 0:
                print(i, flush=True)
    summary = {}
    for h in HEROES:
        levels = {
            k: {f: sum(r[f] for r in d[h]) for f in FIELDS} for k, d in base.items()
        }
        delta = {}
        for k, effects in {
            "build": (-0.5, 0.5, 0.5, -0.5),
            "combat": (-0.5, 0.5, -0.5, 0.5),
            "interaction": (1, 1, -1, -1),
        }.items():
            delta[k] = {
                f: paired(
                    [
                        sum(x * r[f] for x, r in zip(effects, b, strict=True))
                        for b in zip(
                            *(
                                base[v][h]
                                for v in ("parent", "joint", "build", "combat")
                            ),
                            strict=True,
                        )
                    ]
                )
                for f in FIELDS
            }
        summary[h] = {"sums": levels, "effects": delta}
        print(h, levels)
    paths = [
        "g146_swap.py",
        "g146_play.py",
        "g67_eval.py",
        "g65_panel.py",
        play.file("joint"),
        play.file("parent"),
    ]
    out = {
        "heroes": summary,
        "actors": {k: play.stamp(k) for k in ("parent", "joint")},
        "source": {str(p): digest(Path(p)) for p in paths},
        "runs": len(jobs),
    }
    (play.BASE / "swap.json").write_text(encode(base) + "\n")
    out["source"][str(play.BASE / "swap.json")] = digest(play.BASE / "swap.json")
    Path("results/graph146-swap.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
