"""Post-hoc evaluation only. Compare every legal discard in the aligned suffixes."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import g139_timing as t
from g26_eval import encode
from g56_policy import offset
from g129_startup import observe, softmax
from v8_collect import digest

REF = Path("results/graph139-timing.json")
OUT = Path("results/graph139-discard.json")
FRESH = range(139970000, 139970016)


def collect(meta):
    before, _ = t.launch("joint")
    fight = str(meta["fight"])
    prefix = before["trace54"][: meta["through"] + 1]
    jobs = []
    aligned = 0
    for stream in meta["streams"]:
        g, rows = t.launch("joint", prefix, stream)
        b = g["bosses"][fight]
        if g["trace54"][: len(prefix)] != prefix or not observe(b)["installed"]:
            raise ValueError("inconsistent prefix")
        probes = {
            i: (turn, z)
            for i, h, turn, _, _, z, *_ in g["probes51"]
            if h == int(fight) and i >= len(prefix)
        }
        options = [r for r in rows if r["index"] in probes and r["dtype"] == 2]
        log = [(i, turn, e) for i, (turn, _, _, e) in b["events"] if e[0] == "discard"]
        if len(options) != len(log) or any(
            probes[r["index"]][0] != turn
            or not (r["cls_kind"] == 6).all()
            or t.decision(r, r["a"]) != (e[2], e[1] in b["observed"][i][1])
            for r, (i, turn, e) in zip(options, log, strict=True)
        ):
            continue
        aligned += 1
        for r, (i, turn, _) in zip(options, log, strict=True):
            j, n, a = r["index"], r["n_classes"], r["a"]
            opts = [t.decision(r, x) for x in range(n)]
            if not any(flag for _, flag in opts):
                continue
            if g["trace54"][j] != [2, a, n]:
                raise ValueError("discard index mismatch")
            z = np.asarray(r["logits"], dtype=float)
            raw = z - offset(probes[j][1]) / 0.30 if n >= 2 else z
            # Recompute the other search at exactly this menu and verify the raw tower.
            same = g["trace54"][:j]
            alt, states = t.launch("context", same, stream)
            if alt["trace54"][:j] != same or alt["restart62"] != j:
                raise ValueError("wrong search replay")
            row = next(x for x in states if x["index"] == j)
            sig = hashlib.sha256()
            for field in (
                "cat",
                "cont",
                "sec",
                "cls_kind",
                "cls_tok",
                "tok_flags",
                "pool_tok",
                "pool_vid",
                "pool_w",
                "n_classes",
                "dtype",
            ):
                if not np.array_equal(row[field], r[field]):
                    raise ValueError("wrong state")
                sig.update(np.asarray(r[field]).tobytes())
            old_z = np.asarray(row["logits"], dtype=float)
            backup = next(x[5] for x in alt["probes51"] if x[0] == j)
            if not np.allclose(raw, old_z - offset(backup) / 0.30, atol=6e-6, rtol=0):
                raise ValueError("different raw combat scores")
            jobs.append(
                (
                    stream,
                    fight,
                    g["trace54"][:j],
                    b["events"][:i],
                    turn,
                    opts,
                    a,
                    softmax(raw),
                    softmax(z),
                    softmax(old_z),
                    sig.hexdigest(),
                )
            )
    goal = meta["counts"]["joint"]
    if (aligned, len(jobs), sum(int(r[5][r[6]][1]) for r in jobs)) != (
        goal["aligned"],
        goal["sly_menus"],
        goal["sly_picks"],
    ):
        raise ValueError("incomplete exposure")
    return jobs


def run(job):
    stream, fight, prefix, old, turn, opts, a, raw, policy, prev, signature = job
    arms = []
    for ix, (name, flag) in enumerate(opts):
        cut = [*prefix, [2, ix, len(opts)]]
        values = []
        for s in FRESH:
            g, _ = t.launch("joint", cut, s)
            if (
                g["trace54"][: len(cut)] != cut
                or g["restart62"] != len(cut)
                or g["practice"]
                or g["retry"]
                or "cap" in g
            ):
                raise ValueError("invalid trial")
            b = g["bosses"][fight]
            i = len(old)
            e = b["events"][i][1][3]
            if (
                b["events"][:i] != old
                or e[0] != "discard"
                or (e[2], e[1] in b["observed"][i][1]) != (name, flag)
            ):
                raise ValueError(("discard did not match", stream, turn, name, flag, e))
            o = observe(b)
            values.append([o[x] for x in ("cleared", "battle_score", "marked_auto")])
        arms.append(
            {
                "option": name,
                "flag": flag,
                "mass": float(policy[ix]),
                "raw": float(raw[ix]),
                "original_search": float(prev[ix]),
                "means": np.mean(values, axis=0).tolist(),
            }
        )
    return {
        "stream": stream,
        "state_id": signature,
        "turn": turn,
        "at": len(prefix),
        "action": a,
        "arms": arms,
    }


def stats(rows):
    pools = {}
    for chosen in [False, True]:
        sub = [r for r in rows if r["arms"][r["action"]]["flag"] == chosen]
        mixed = [r for r in sub if {a["flag"] for a in r["arms"]} == {False, True}]
        pairs = []
        for r in mixed:
            other = [a["means"] for a in r["arms"] if a["flag"] != chosen]
            same = r["arms"][r["action"]]["means"]
            pairs.append([same, np.mean(other, axis=0)])
        pools["flagged" if chosen else "unflagged"] = {
            "n": len(sub),
            "mixed": len(mixed),
            "streams": len({r["stream"] for r in mixed}),
            "actual_then_alternative": np.mean(pairs, axis=0).tolist()
            if pairs
            else None,
            "higher_clear": sum(int(v[0] < u[0]) for v, u in pairs),
            "lower_clear": sum(int(v[0] > u[0]) for v, u in pairs),
            "mean_flagged_mass": [
                float(
                    np.mean([sum(a[x] for a in r["arms"] if a["flag"]) for r in mixed])
                )
                for x in ("raw", "mass")
            ]
            if mixed
            else None,
        }
    return pools


def main():
    meta = json.loads(REF.read_text())
    if any(
        meta["actors"][key] != t.play.stamp(key) for key in ("joint", "context")
    ) or set(FRESH) & set(meta["streams"]):
        raise ValueError("treatment drift")
    jobs = collect(meta)
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs))
    summary = stats(rows)
    out = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                REF,
                "diagnose_discards139.py",
                "g56_policy.py",
                "g129_startup.py",
                "g139_timing.py",
                t.play.BIN,
            )
        },
        "streams": list(FRESH),
        "columns": ["cleared", "battle_score", "marked_auto"],
        "summary": summary,
        "n_trials": len(FRESH) * sum(len(r["arms"]) for r in rows),
        "menus": rows,
    }
    OUT.write_text(encode(out) + "\n")
    print(out["n_trials"], summary)


if __name__ == "__main__":
    main()
