"""Paired whole trajectories with the final token policy and different graph readouts."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g39_design import OUT
from g39_eval import METRICS, POLICIES, jobs, lock, read, replay
from g39_report import cell, load_vocab, save
from v8_collect import digest


def graph(data, mode):
    if not data.get("context39"):
        raise ValueError("missing learned channel")
    if mode == "off":
        return {"coefficients": [0.0] * 10}
    if mode == "direct":
        return {"coefficients": data["coefficients"]}
    if mode == "heavy":
        return dict(data, coefficients=[4 * v for v in data["coefficients"]])
    raise ValueError(mode)


def signature(r):
    return [(m[0], m[1], m[2], m[2][m[3]]) for m in r["picks"]]


def changes(rows, control):
    cases = 0
    changed = 0
    menu_drift = 0
    for a, b in zip(rows, control, strict=True):
        if a["opening"] != b["opening"]:
            raise ValueError("unpaired start")
        x, y = signature(a), signature(b)
        cases += bool(x or y)
        if x != y:
            first = next(((v, w) for v, w in zip(x, y, strict=False) if v != w), None)
            if first is None or first[0][:3] != first[1][:3]:
                menu_drift += 1
            else:
                changed += 1
    return {
        "eligible": cases,
        "different_first_action": changed,
        "other_divergence": menu_drift,
    }


def run(n):
    check = lock("tokens")
    parent = POLICIES["tokens"]
    control = read("tokens", True)
    vocab = load_vocab()
    data = {"lock": check, "script": digest(Path(__file__)), "modes": {}}
    for mode in ("off", "direct", "heavy"):
        with TemporaryDirectory(dir=OUT) as d:
            path = Path(d)
            for f in ("build.e2ew", "combat.e2ew"):
                (path / f).symlink_to((parent / f).resolve())
            obj = graph(json.loads((parent / "edges.json").read_text()), mode)
            (path / "edges.json").write_text(encode(obj))
            tag = "readout39-" + mode
            POLICIES[tag] = path
            try:
                with ThreadPoolExecutor(n) as pool:
                    rs = list(pool.map(replay, jobs(tag, True)))
            finally:
                del POLICIES[tag]
            data["modes"][mode] = {"weights": identity(path)}
            for h in HEROES:
                rows = [r for r in rs if r["hero"] == h]
                data["modes"][mode][h] = dict(
                    cell=cell(rows, vocab),
                    diff=contrast(rows, control[h], METRICS),
                    **changes(rows, control[h]),
                )
                print(
                    mode,
                    h,
                    data["modes"][mode][h]["different_first_action"],
                    flush=True,
                )
    if check != lock("tokens"):
        raise ValueError("policy changed")
    save("-graph", data)


if __name__ == "__main__":
    run(int(sys.argv[1]))
