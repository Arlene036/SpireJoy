"""Change battle search at the same Act 2 boss state. No training on this panel."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g76_schedule import HOLD
from g80_mix import BIN
from g82_exam import score, start
from g82_play import settings, stamp
from v8_collect import digest

BASE = Path("runs/g83")
MODE = {
    "base": (3, 4, 30, 130, 33, 65, 1),
    "short": (3, 4, 30, 130, 69, 0, 1),
    "wide": (3, 12, 30, 130, 33, 65, 1),
    "long": (3, 4, 30, 130, 36, 85, 1),
    "attack": (3, 4, 14, 130, 33, 65, 1),
    "save": (3, 4, 30, 260, 33, 65, 1),
    "widecold": (3, 12, 30, 130, 33, 65, 0.3),
    "cold": (3, 4, 30, 130, 33, 65, 0.3),
}


def command(h, s, k):
    c, e = settings("strict", h, s, False)
    n, m, d, p, mode, discount, temp = MODE[k]
    c[0] = BIN
    e.update(
        SPIRE_BLIND51=f"{n},{m},{d},110,{p},150,{mode},4",
        SPIRE_EXTRA54=str(discount),
        SPIRE_FAMILIES60=f"{temp},1,1",
        SPIRE_TRAIL54="1",
    )
    return c, e


def check(job):
    k, (h, s, _, cut, _), r = job
    cmd, e = command(h, s, k)
    e["SPIRE_PREFIX62"] = encode(cut)
    g = json.loads(execute(cmd, e).stdout)
    j, menu = start(g, len(cut))
    b = g["bosses"][str(j)]
    out = {
        "direct": int(b["cleared"]),
        "direct_j": score(b),
        "caps": int("cap" in g),
        "turns": b["turns"],
        "won": int(g["won"]),
    }
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"] != len(cut)
        or g["trace54"][: len(cut)] != cut
        or r["hero"] != h
        or r["opening"] != s
        or menu != r["start"][0]
        or b["act"] != 2
        or b["room"] != "boss"
    ):
        raise ValueError("unmatched boss")
    if k in ("base", "cold") and any(out[q] != r[q] for q in ("direct", "direct_j")):
        raise ValueError("failed to reproduce benchmark")
    return {"hero": h, "opening": s, **out}


def inputs():
    return [x for x in json.loads(HOLD.read_text()) if x[2] == "fight"]


def main(n):
    BASE.mkdir(parents=True, exist_ok=True)
    rows = inputs()
    source = {
        "panel": digest(HOLD),
        "actor": stamp("strict"),
        "code": digest(Path(__file__)),
        "binary": digest(BIN),
    }
    totals = {}
    with ThreadPoolExecutor(n) as pool:
        for k, config in MODE.items():
            target = BASE / (k + ".screen")
            header = {**source, "config": config}
            ref = Path("runs/g82") / ("sharpen.exam" if k == "cold" else "strict.exam")
            reference = [
                r
                for r in map(json.loads, ref.read_text().splitlines()[1:])
                if r["act"] == 2
            ]
            done = []
            if target.exists():
                with target.open() as f:
                    if next(f).strip() != encode(header):
                        raise ValueError("unrelated panel")
                    done = list(map(json.loads, f))
            jobs = [(k, x, r) for x, r in zip(rows, reference, strict=True)]
            with target.open("a") as f:
                if not f.tell():
                    print(encode(header), file=f)
                for row in pool.map(check, jobs[len(done) :]):
                    print(encode(row), file=f, flush=True)
                    done.append(row)
            if [(r["hero"], r["opening"]) for r in done] != [
                tuple(x[:2]) for x in rows
            ]:
                raise ValueError("changed order")
            totals[k] = done
            print(
                k,
                [sum(r["direct"] for r in done if r["hero"] == h) for h in HEROES],
                flush=True,
            )
    result = {
        **source,
        "modes": MODE,
        "logs": {k: digest(BASE / (k + ".screen")) for k in MODE},
        "heroes": {},
    }
    for h in HEROES:
        cell = result["heroes"][h] = {}
        for k, records in totals.items():
            pairs = [
                (r, b)
                for r, b in zip(records, totals["base"], strict=True)
                if r["hero"] == h
            ]
            cell[k] = {
                "n": len(pairs),
                "rescued": sum(a["direct"] > b["direct"] for a, b in pairs),
                "lost": sum(a["direct"] < b["direct"] for a, b in pairs),
                "totals": {
                    m: sum(a[m] for a, _ in pairs)
                    for m in ("direct", "direct_j", "caps", "turns", "won")
                },
                "deltas": {
                    m: paired([a[m] - b[m] for a, b in pairs])
                    for m in ("direct", "direct_j")
                },
            }
    Path("results/graph83-screen.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
