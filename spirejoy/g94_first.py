"""Replay fixed legal hands, then compare one decision with unchanged continuations."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g56_policy import offset
from g65_panel import paired
from g88_fights import PANEL, ROOT
from g88_play import settings as historical
from g88_play import stamp as origin
from g94_play import BASE, STUDENTS, settings, stamp
from v8_collect import digest
from v9_data import decode

SALTS = (0, 94011, 94017)
CACHE = BASE / "first.json"
OUT = Path("results/graph94-first.json")
UNSTABLE = {"logits", "a", "edge", "returns", "row", "sample"}


def jobs():
    doc = json.loads(PANEL.read_text())
    if doc["actor"] != origin("middle") or doc["code"] != digest(Path("g88_fights.py")):
        raise ValueError("hands changed")
    return [m for h in HEROES for a in doc["heroes"][h].values() for m in a["valid"]]


def checkpoint(record):
    p = ROOT / record["file"]
    if digest(p) != record["hash"]:
        raise ValueError("capture changed")
    with np.load(p, allow_pickle=False) as d:
        return {k: v.item() if v.ndim == 0 else v for k, v in d.items()}


def capture(record):
    h, act, s = Path(record["file"]).stem.split("-")
    state = checkpoint(record)
    c, e = historical("middle", h, int(s), False)
    e["SPIRE_TRAIL54"] = "1"
    old = json.loads(execute(c, e).stdout)
    j = state["index"]
    prefix = old["trace54"][:j]
    if old["trace54"][j] != [state["dtype"], state["a"], state["n_classes"]]:
        raise ValueError("wrong original hand")
    out = {}
    for key in ("practice_four", "practice"):
        offsets = []
        for salt in SALTS:
            c, e = settings(key, h, int(s), False)
            e.update(
                SPIRE_PREFIX62=encode(prefix),
                SPIRE_TRAIL54="1",
                SPIRE_SCHEDULE54=encode([[j, salt, 65]]),
            )
            with TemporaryDirectory() as tmp:
                c[5:7] = ["trace-cal", Path(tmp) / "hand"]
                result = json.loads(execute(c, e).stdout)
                snap = next(decode(c[6]))
            test = result["probes51"][0]
            if (
                result["trace54"][:j] != prefix
                or result["restart62"] != j
                or test[0] != j
                or test[4] != int(act)
            ):
                raise ValueError("prefix mismatch")
            if any(
                not np.array_equal(snap[k], state[k]) for k in state.keys() - UNSTABLE
            ):
                raise ValueError("different legal actions or input tokens")
            edge = offset(test[5])
            raw = snap["logits"] - edge
            if not offsets and key == "practice_four":
                anchor = raw
            elif not np.allclose(anchor, raw, atol=5e-6, rtol=0):
                raise ValueError("network drift")
            offsets.append(edge.tolist())
        out[key] = offsets
    return {"id": record["hash"], "hero": h, "act": int(act), "offsets": out}


def signature():
    return {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL),
        "control": [stamp(k) for k in ("practice", "practice_four")],
    }


def collect(n):
    records = jobs()
    with ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(capture, records))
    CACHE.write_text(encode({"lock": signature(), "rows": rows}))
    print("captured", len(rows))


def decision(p, values, edges):
    if (
        not np.isfinite(values).all()
        or len(p) != len(values)
        or not np.isfinite(p).all()
        or np.min(p) < 0
        or not np.isclose(sum(p), 1)
    ):
        raise ValueError("invalid hand")
    w = np.asarray(edges, dtype=float)
    if w.shape != (len(SALTS), len(p)) or not np.isfinite(w).all():
        raise ValueError("missing paired draws")
    w = np.exp(w - w.max(1, keepdims=True)) * p
    w /= w.sum(1, keepdims=True)
    # Each salt contributes equally. Outcomes are from the same continuation policy.
    return w @ values, w.argmax(1)


def analyze():
    import torch

    from g81_gate import predict
    from g94_audit import actor

    torch.set_num_threads(1)
    doc = json.loads(CACHE.read_text())
    records = jobs()
    if doc["lock"] != signature() or [q["id"] for q in doc["rows"]] != [
        r["hash"] for r in records
    ]:
        raise ValueError("stale teacher")
    data = {h: [] for h in HEROES}
    for record, meta in zip(records, doc["rows"], strict=True):
        s = checkpoint(record)
        values = s.pop("returns")
        if values.shape != (2, record["options"], 6):
            raise ValueError("missing held trajectories")
        s["edge"] = np.zeros_like(s["edge"])
        data[meta["hero"]].append((meta, s, values.mean(0)[:, [0, 2, 1]]))
    summary = {
        **signature(),
        "actors": {k: stamp(k) for k in STUDENTS},
        "fields": ["clear", "battle_J", "run_J"],
        "salts": list(SALTS),
    }
    for hero, items in data.items():
        rows = [(m, r) for m, r, _ in items]
        out = summary[hero] = {
            "hands": len(rows),
            "actions": sum(len(v) for _, _, v in items),
            "informative": sum(int(np.ptp(v[:, 0]) > 0) for _, _, v in items),
        }
        for k in STUDENTS:
            p = predict(actor(k), rows)
            values = {name: [] for name in ("net", "four", "ten")}
            flips = []
            for (m, _, y), prob in zip(items, p, strict=True):
                values["net"].append(prob @ y)
                a, i = decision(prob, y, m["offsets"]["practice_four"])
                b, j = decision(prob, y, m["offsets"]["practice"])
                flips.append(float(np.mean(i != j)))
                values["four"].append(a.mean(0))
                values["ten"].append(b.mean(0))
            out[k] = {
                "top_change": paired(flips),
                "means": {a: np.mean(q, axis=0).tolist() for a, q in values.items()},
            }
            for x, y in (("ten", "four"), ("four", "net"), ("ten", "net")):
                out[k][x + "-" + y] = [
                    paired(z) for z in (np.array(values[x]) - values[y]).T
                ]
    OUT.write_text(encode(summary) + "\n")


if __name__ == "__main__":
    if int(sys.argv[1]):
        collect(int(sys.argv[1]))
    else:
        analyze()
