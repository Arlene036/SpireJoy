"""Compare raw policies on exactly the same new hands, with a frozen search reference."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import g112_entries as entries
from g26_eval import HEROES, encode
from g26_model import batch
from g53_screen import execute
from g56_policy import offset
from g65_panel import paired
from g76_train import read_net
from g112_bank import load
from g112_play import ARMS, CELLS, folder, held, settings, stamp
from v8_collect import digest
from v9_data import decode

REF = "save_old"
RESULT = Path("results/graph112-transfer.json")


def run(c, e):
    dest = Path(c[6])
    x = execute(c, e)
    meta = json.loads(x.stdout)
    dest.with_suffix(".json").write_text(encode(meta["probes51"]))
    return x


def capture(job):
    r, expected = job
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "states.bin"

        def traced(*args):
            c, e = settings(*args)
            c[5:7] = ["trace-cal", dest]
            return c, e

        replay = entries.simulate(("hold", REF, r, 0), traced)
        if replay != expected:
            raise ValueError("changed stream")
        probes = {v[0]: v for v in json.loads(dest.with_suffix(".json").read_text())}
        rows = []
        for v in decode(dest):
            if not v["is_combat"] or v["n_classes"] < 2:
                continue
            _, idx, _, typ, act, scores, _, _ = probes.pop(v["index"])
            if typ != v["dtype"] or v["index"] < len(r["cut"]) or idx < r["first"]:
                raise ValueError("bad state alignment")
            if act == 2 and idx - r["first"] < 3:
                v.update(
                    logits=v["logits"] * np.float32(0.30), search=offset(scores), a=0
                )
                rows.append(v)
        if probes or not rows:
            raise ValueError("missing search evidence")
        return rows


def score(rows, actors):
    data = {k: [] for k in actors}
    error = 0
    for j in range(0, len(rows), 32):
        group = rows[j : j + 32]
        b, e, z, mask = batch(group)
        for k, net in actors.items():
            raw = net(b, e)
            for r, x, y, m in zip(group, raw, z, mask, strict=True):
                target = y[m].double()
                pred = x[m].double()
                if k == "control":
                    delta = (
                        (target - pred - torch.as_tensor(r["search"]))
                        .abs()
                        .max()
                        .item()
                    )
                    if not np.isfinite(delta) or delta > 5e-4:
                        raise ValueError(("search mismatch", delta))
                    error = max(error, delta)
                p = target.log_softmax(0)
                play = np.isin(r["cls_kind"], [1, 2])
                kl = (p.exp() * (p - pred.log_softmax(0))).sum().item()
                hit = int(pred.argmax() == target.argmax())
                choice = (
                    int(pred[play].argmax() == target[play].argmax())
                    if play.sum() >= 2
                    else np.nan
                )
                data[k].append([kl, hit, choice])
    return data, error


def summary(groups):
    ans = {}
    a = {k: [] for k in CELLS}
    for d in groups:
        for k in CELLS:
            v = np.asarray(d[k])
            # Decompose agreement into copying a search-induced change and
            # preserving an ordering already shared by the reference actor.
            same = np.asarray(d["control"])[:, 1].astype(bool)
            a[k].append(
                [
                    *v[:, :2].mean(0),
                    np.nanmean(v[:, 2]) if np.isfinite(v[:, 2]).any() else np.nan,
                    v[~same, 1].mean() if (~same).any() else np.nan,
                    v[same, 1].mean() if same.any() else np.nan,
                ]
            )
    for i, t in enumerate(("kl", "top", "card_top", "corrected", "preserved")):
        b = {k: np.asarray(v)[:, i] for k, v in a.items()}
        ok = np.isfinite(b["control"])
        if any(not np.array_equal(ok, np.isfinite(v)) for v in b.values()):
            raise ValueError("unpaired targets")
        if not ok.any():
            ans[t] = {"openings": 0, "menus": 0}
            continue
        ans[t] = {
            "openings": int(ok.sum()),
            "menus": sum(
                int(
                    (
                        np.isfinite(np.asarray(d["control"])[:, i])
                        if i < 3
                        else np.asarray(d["control"])[:, 1] == (i - 3)
                    ).sum()
                )
                for d in groups
            ),
            "means": {k: float(v[ok].mean()) for k, v in b.items()},
            "differences": {
                x + "-" + y: paired(b[x][ok] - b[y][ok])
                for x, y in [
                    ("full", "control"),
                    ("local", "control"),
                    ("full", "local"),
                ]
            },
        }
    return ans


def jobs(h):
    starts = load("hold")[h]
    ref = [x for x in held(REF) if x["hero"] == h and not x["rep"]]
    return list(zip(starts, ref, strict=True))


def main(n):
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "data": digest(entries.path("hold", REF)),
        "networks": {k: stamp(k)["source"] for k in CELLS},
        "max_error": 0,
    }
    nets = {k: read_net(folder(ARMS[k])) for k in CELLS}
    with (
        torch.no_grad(),
        patch.object(entries, "execute", run),
        ThreadPoolExecutor(n) as pool,
    ):
        for h in HEROES:
            groups = []
            for rows in pool.map(capture, jobs(h)):
                values, err = score(rows, nets)
                out["max_error"] = max(out["max_error"], err)
                groups.append(values)
            out[h] = summary(groups)
            print(h, out[h]["kl"], flush=True)
    RESULT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
