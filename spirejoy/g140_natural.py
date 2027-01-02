"""Decision-level interventions at identical natural states. Evaluation only."""

import json
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import g140_play as play
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g27_graph import COEFS
from g57_context import soft
from g65_panel import paired
from g92_match import project
from g111_graph import SOURCE
from g131_events import evidence
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


def nested(row, pick, plain):
    at, _, _, z, edge, actual = row
    act, _, options, _, j = pick
    if at != j or plain[0] != j or len(z) != len(options):
        raise ValueError("wrong decision")
    cards = np.asarray([k == 17 for k, _ in options])
    skip = np.asarray([k == 18 for k, _ in options])
    e = np.asarray(edge)
    if np.any(e[~cards]):
        raise ValueError("unexpected graph input on non-card action")
    p = {
        "both": project(z, edge, cards, 1),
        "fixed": project(plain[1], edge, cards, 1),
        "learned": project(z, edge, cards, 0),
        "neither": project(plain[1], edge, cards, 0),
    }
    error = float(np.max(abs(p["both"] - soft(np.asarray(actual)))))
    if error > 3e-6 or (not np.any(e) and not np.array_equal(p["fixed"], p["both"])):
        raise ValueError("graph replay drift")
    return act, cards, skip, p, error


def impact(p, skip):
    r = Counter(menus=1, with_skip=int(skip.any()))
    for tag in ("fixed", "learned", "neither"):
        x, y = p["both"], p[tag]
        r[tag + "_flip"] += int(x.argmax() != y.argmax())
        r[tag + "_tv"] += float(np.abs(x - y).sum() * 0.5)
        ds = float((x - y)[skip].sum())
        r[tag + "_skip"] += ds
        r[tag + "_abs_skip"] += abs(ds)
        r[tag + "_skip_flip"] += int(skip[x.argmax()] != skip[y.argmax()])
    return r


def alignment(cards, edge, before, after):
    """Count ordered effects once per pair, without softmax or a skip denominator."""
    i, j = np.triu_indices(len(cards), 1)
    bias = np.asarray(edge) @ COEFS["strong"]
    gap = bias[i] - bias[j]
    keep = cards[i] & cards[j] & (np.abs(gap) > 1.0e-6)
    if not keep.any():
        return None

    def oriented(z):
        z = np.asarray(z)
        return np.sign(gap[keep]) * (z[i] - z[j])[keep]

    old = oriented(before)
    delta = oriented(after) - old
    strength = np.abs(gap[keep])
    return {
        "prior_against": float(np.mean(old < 0)),
        "now_against": float(np.mean(old + delta < 0)),
        "opposing": float(np.mean(delta < -1.0e-6)),
        "reinforcing": float(np.mean(delta > 1.0e-6)),
        "offset": float(np.mean(delta)),
        "fixed_gap": float(np.mean(strength)),
        "cancel": float(np.mean(delta <= -strength)),
    }


def observe(rs, vocab, focus):
    counts = defaultdict(Counter)
    by_card = defaultdict(Counter)
    align = Counter()
    top = 0.0
    samples = []
    for r in rs:
        local = Counter()
        for state, pick, plain in zip(
            r["context57"], r["picks"], r["plain138"], strict=True
        ):
            act, take, skip, p, err = nested(state, pick, plain)
            top = max(top, err)
            v = impact(p, skip)
            a = alignment(take, state[4], plain[1], state[3])
            if a:
                align.update(a)
                align["n"] += 1
            local.update(v)
            for t in (
                "all",
                f"act{act}",
                "signal" if np.any(state[4]) else "no_signal",
            ):
                counts[t].update(v)
            cards = np.asarray(
                [
                    vocab[i][1].removesuffix("_CARD") if k == 17 else ""
                    for k, i in pick[2]
                ]
            )
            for c in set(cards) & set(focus):
                mask = cards == c
                by_card[c].update(
                    menus=1,
                    picked=int(mask[pick[3]]),
                    direct_input=int(np.any(np.asarray(state[4])[mask])),
                )
                for k, prob in p.items():
                    by_card[c][k] += float(prob[mask].sum())
        if local["menus"]:
            samples.append(local)
    return {
        "groups": counts,
        "alignment": align,
        "cards": by_card,
        "max_error": top,
        "per_opening": {
            k: paired([s[k] / s["menus"] for s in samples]) for k in samples[0]
        },
    }


def runs(rows):
    """Restrict persistence to the same act and keep older all-act totals to reconcile."""
    prior = None
    longest = 0
    run = 0
    broad = 0
    hard = 0
    previous_hard = False
    for act, room, clear, _, theme in rows:
        if clear and theme:
            broad |= int(run > 0)
            run = run + 1 if act == prior else 1
            longest = max(longest, run)
            hard |= int(run >= 2 and (previous_hard or room in ("elite", "boss")))
        else:
            run = 0
        prior = act
        previous_hard = room in ("elite", "boss")
    return (broad, int(longest >= 2), int(longest >= 3), hard)


def windows(job):
    k, h, s, sha, whole = job
    p = play.path(k, h, s)
    if digest(p) != sha:
        raise ValueError("trajectory mismatch")
    g = json.loads(zlib.decompress(p.read_bytes()))
    b = g["bosses"]
    scores = [
        scalar(credit(x, limit=window(x, True))[0])
        for x in (b[str(i)] for i in range(len(b)))
    ]
    if abs(sum(scores) / max(len(scores), 1) - whole) > 1e-6:
        raise ValueError("unmatched joy")
    sustain = runs(evidence(b[str(i)], h) for i in range(len(b)))
    if len(scores) < 6:
        return sustain, None
    early, late = sum(scores[:3]) / 3, sum(scores[-3:]) / 3
    return sustain, (early, late, whole)


def temporal(points):
    valid = [p for p in points if p]
    return {
        "n": len(valid),
        "first": paired([e for e, _, _ in valid]),
        "last": paired([l for _, l, _ in valid]),
        "change": paired([l - e for e, l, _ in valid]),
        "late_high": sum(l >= 0.70 for _, l, _ in valid),
        "late_high_only": sum(l >= 0.70 and w < 0.70 for _, l, w in valid),
    }


def main(workers):
    vocab = load_vocab()
    focus = json.loads(SOURCE.read_text())["community"]
    paths = [
        SOURCE,
        Path("g140_natural.py"),
        Path("g92_match.py"),
        Path("joyrm/settled30.py"),
        Path("g131_events.py"),
        Path("g91_receipts.py"),
        Path("g118_receipts.py"),
    ]
    out = {"graph": {}, "windows": {}}
    persistence = {h: {} for h in HEROES}
    with ProcessPoolExecutor(workers) as pool:
        for k in ("joint", "local", "context", "bridge", "guard", "binary", "practice"):
            data = play.read(k)
            paths.append(play.file(k))
            out["windows"][k] = {}
            for h in HEROES:
                if k == "joint":
                    out["graph"][h] = observe(data[h], vocab, focus[h])
                jobs = [
                    (k, h, x["opening"], x["event_hash"], x["complete_j"])
                    for x in data[h]
                ]
                raw, points = zip(*pool.map(windows, jobs, chunksize=16), strict=True)
                persistence[h][k] = np.array(raw)
                out["windows"][k][h] = temporal(points)
                print(k, h, out["windows"][k][h]["late_high_only"], flush=True)
    out["sustain"] = {}
    for h, actors in persistence.items():
        out["sustain"][h] = {
            "totals": {k: a.sum(0).tolist() for k, a in actors.items()},
            "contrasts": {
                a + "-" + b: [paired(d) for d in (actors[a] - actors[b]).T]
                for a, b in play.PAIRS
            },
        }
    out["source"] = {str(p): digest(p) for p in paths}
    Path("results/graph140-natural.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
