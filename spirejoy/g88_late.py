"""Exploratory Act 2 complement to the mostly early restraint panel."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset, pay
from g76_schedule import HOLD
from g87_schedule import curriculum
from g88_play import BASE, settings, stamp
from v8_collect import digest
from v9_data import decode

ROOT = BASE / "late"


def jobs():
    seen = {x[1] for b in curriculum() for x in b}
    out = []
    for h, s, k, path, _ in json.loads(HOLD.read_text()):
        if k != "fight":
            continue
        if s in seen:
            raise ValueError("non-independent start")
        seen.add(s)
        j = next(
            (
                i
                for i in reversed(range(len(path)))
                if path[i][0] == 10 and path[i][2] >= 2
            ),
            None,
        )
        out.append((h, s, path[:j] if j is not None else None))
    if len(out) != 256:
        raise ValueError("holdout changed")
    return out


def collect(job):
    h, s, cut = job
    if cut is None:
        return h, s, "missing"
    j = len(cut)
    cmd, e = settings("middle", h, s, False)
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_STREAM=str(88900000 + s),
        SPIRE_PREFIX62=encode(cut),
        SPIRE_FORK53="10",
        SPIRE_REPS53="3",
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        p = Path(tmp) / "steps"
        cmd[5:7] = ["sweep", p, str(j)]
        g, *arms = map(json.loads, execute(cmd, e).stdout.splitlines())
        row = next(decode(p))
    if (
        g["restart62"] != j
        or g["trace54"][:j] != cut
        or row["index"] != j
        or row["dtype"] != 10
    ):
        raise ValueError("prefix mismatch")
    n = row["n_classes"]
    f = offset(g, j, False)
    ((act, floor, offer, idx, _at),) = [m for m in g["picks"] if m[-1] == j]
    if (
        idx != row["a"]
        or len(offer) != n
        or any(x["retry"] or x["practice"] for x in [g, *arms])
        or [a["fork"] for a in arms]
        != [[j, act, u, i, n] for u in range(3) for i in range(n)]
        or any(arms[idx][k] != g[k] for k in ("floor", "deck", "won", "bosses"))
        or any(
            a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f) for a in arms
        )
    ):
        raise ValueError("unmatched alternatives")
    if act != 2:
        return h, s, "other_act"
    if "cap" in g or any("cap" in a for a in arms):
        return h, s, "cap"
    kinds = row["cls_kind"]
    if n < 3 or (kinds == 17).sum() != n - 1 or (kinds == 18).sum() != 1:
        return h, s, "format"
    (info,) = [x for x in g["kg"] if x[0] == j]
    row["edge"] = np.array(info[4])
    returns = np.asarray([pay(a, f) for a in arms[n:]]).reshape(2, n, 9)
    p = ROOT / f"{s}.npz"
    np.savez_compressed(p, **row, returns=returns, floor=floor)
    return h, s, digest(p)


def manifest():
    return {
        "code": digest(Path(__file__)),
        "source": digest(HOLD),
        "actor": stamp("middle"),
    }


def collect_all(n):
    ROOT.mkdir(parents=True, exist_ok=True)
    data = {"inputs": manifest(), "records": []}
    with ProcessPoolExecutor(n) as pool:
        for r in pool.map(collect, jobs()):
            data["records"].append(r)
            if len(data["records"]) % 64 == 0:
                print(len(data["records"]), flush=True)
    (ROOT / "index.json").write_text(encode(data))


def report():
    from collections import Counter

    import torch

    from g81_gate import predict
    from g88_restraint import ACTORS, actor, inspect

    torch.set_num_threads(1)
    data = json.loads((ROOT / "index.json").read_text())
    if data["inputs"] != manifest():
        raise ValueError("different holdout")
    out = {
        "inputs": manifest(),
        "index": digest(ROOT / "index.json"),
        "analysis": digest(Path("g88_restraint.py")),
        "models": {k: stamp(k) for k in ACTORS},
        "heroes": {},
    }
    for hero in HEROES:
        rows = []
        status = Counter()
        for (h, s, tag), job in zip(data["records"], jobs(), strict=True):
            if (h, s) != job[:2]:
                raise ValueError("order mismatch")
            if h != hero:
                continue
            if len(tag) != 64:
                status[tag] += 1
                continue
            p = ROOT / f"{s}.npz"
            if digest(p) != tag:
                raise ValueError("mutated sample")
            with np.load(p, allow_pickle=False) as z:
                r = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
            status["ok"] += 1
            rows.append(({"take": r["cls_kind"] == 17, "returns": r.pop("returns")}, r))
        for q, (_, r) in zip(predict(actor("middle"), rows), rows, strict=True):
            if not np.allclose(
                q, torch.tensor(r["logits"]).softmax(0).numpy(), atol=5e-6, rtol=0
            ):
                raise ValueError("reference policy mismatch")
        out["heroes"][hero] = {
            "status": status,
            "options": sum(r["n_classes"] for _, r in rows),
            "results": {k: inspect(k, rows) for k in ACTORS},
        }
    Path("results/graph88-late.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if int(sys.argv[1]):
        collect_all(int(sys.argv[1]))
    else:
        report()
