"""Replay rare first-play menus from a locked cohort without changing its policy."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g56_policy import offset
from g79_eval import file, read
from g80_activation import probability
from g80_play import settings, stamp
from v8_collect import digest
from v9_data import decode


def paired(row, other, first, second, hit, turn):
    for field in (
        "index",
        "dtype",
        "cat",
        "cont",
        "sec",
        "tok_flags",
        "cls_tok",
        "cls_kind",
        "pool_tok",
        "pool_vid",
        "pool_w",
    ):
        if not np.array_equal(row[field], other[field]):
            raise ValueError(("changed state", field))
    old, new = np.asarray(first), np.asarray(second)
    if (
        old.shape != new.shape
        or np.any(new < old)
        or np.any((new != old) & (new != -36))
        or (turn > 2 and np.any(new != old))
    ):
        raise ValueError("unexpected treatment")
    z = row["logits"].astype(float)
    z1 = other["logits"].astype(float)
    raw = z - offset(first)
    if not np.allclose(raw, z1 - offset(second), atol=3e-6, rtol=0):
        raise ValueError("different unassisted logits")
    return {
        "turn": turn,
        "raw_p": probability(raw, hit),
        "sampled_p": probability(z, hit),
        "new_p": probability(z1, hit),
        "eligible": bool(np.any(old[:, hit] != new[:, hit])),
        "changed": bool(np.any(new != old)),
        "top_changed": bool(z.argmax() != z1.argmax()),
    }


def replay(job, capture=False):
    h, r, k, ids = job
    cmd, env = settings("bridge", h, r["opening"], False)
    env.update(SPIRE_TRAIL54="1", SPIRE_CHECK51="1")
    with TemporaryDirectory() as temp:
        p = Path(temp) / "row"
        cmd[5:7] = ["trace-cal", p]
        g = json.loads(execute(cmd, env).stdout)
        if any(r[m] != g[m] for m in ("won", "picks", "floor")):
            raise ValueError("control differs")
        start = min(
            i
            for _, _, cards, a, i in g["picks"]
            if cards[a][0] == 17 and cards[a][1] in ids
        )
        for row in decode(p):
            j = row["index"]
            if j <= start or row["dtype"] != 1:
                continue
            hit = np.isin(row["cat"][row["cls_tok"], 17], ids) & np.isin(
                row["cls_kind"], [1, 2]
            )
            if not hit.any():
                continue
            if hit.all():
                break
            cut = g["trace54"][:j]
            first = next(b for b in g["probes51"] if b[0] == j)
            env["SPIRE_PREFIX62"] = encode(cut)
            env["SPIRE_BLIND51"] = settings("full", h, r["opening"], False)[1][
                "SPIRE_BLIND51"
            ]
            v = json.loads(execute(cmd, env).stdout)
            b = v["probes51"][0]
            if v["trace54"][:j] != cut or b[:5] != first[:5]:
                raise ValueError("prefix mismatch")
            other = next(decode(p))
            if capture:
                return row, offset(first[5]), offset(b[5]), hit
            return dict(
                hero=h,
                card=k,
                opening=r["opening"],
                **paired(row, other, first[5], b[5], hit, b[2]),
            )
    return None


def main(workers):
    source = Path("results/graph79-activation.json")
    reference = json.loads(source.read_text())
    audit = Path("results/graph79-settlement.json")
    if (
        digest(audit) != reference["panel"]
        or digest(file("full")) != json.loads(audit.read_text())["data"]
    ):
        raise ValueError("wrong prior cohort")
    games = read("full")
    vocab = load_vocab()
    tasks = []
    for h, k in dict.fromkeys((x["hero"], x["card"]) for x in reference["rows"]):
        ids = [
            i
            for i, (kind, name) in vocab.items()
            if kind == "card" and name.removesuffix("_CARD") == k
        ]
        tasks.extend(
            (h, r, k, ids) for r in games[h] if "picked" in r["usage"].get(k, [])
        )
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(replay, tasks))
    for old, new in zip(reference["rows"], rows, strict=True):
        if new is None:
            if "sampled_p" in old:
                raise ValueError("lost old menu")
        elif any(
            new[k] != old[k] for k in ("card", "hero", "turn", "sampled_p", "raw_p")
        ):
            raise ValueError("unmatched probabilities")
    output = {
        "control": stamp("bridge"),
        "source": digest(source),
        "code": digest(Path(__file__)),
        "rows": [x for x in rows if x],
    }
    Path("results/graph80-match.json").write_text(encode(output) + "\n")
    print(len(output["rows"]))


if __name__ == "__main__":
    main(int(sys.argv[1]))
