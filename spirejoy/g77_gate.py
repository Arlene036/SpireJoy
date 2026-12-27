"""Measure take versus skip on untouched menus. Select menus without their two test streams."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g53_screen import execute
from g56_policy import offset
from g57_validate import check
from g65_panel import paired
from g69_policy import policy
from g73_probe import diff, summarize
from g73_rare import skip_gap, skip_report
from g77_panel import COUNT, ROOT, START
from g77_play import ARMS, KEYS, folder, home
from g77_runtime import settings, stamp
from g77_train import SAVES, read_net
from v8_collect import digest
from v9_data import decode


def panel(h, previous=False):
    ref = Path(
        "results/graph75-panel.json" if previous else "results/graph77-panel.json"
    )
    root = Path("runs/g75/panel") if previous else ROOT
    start = 190700000 if previous else START
    expected = json.loads(ref.read_text())
    data = []
    for s in range(start, start + COUNT):
        f = root / f"{h}-{s}.json"
        r = json.loads(f.read_text())
        if r["source"] != expected["source"] or (h, s) != (r["hero"], r["opening"]):
            raise ValueError("different policy or menu")
        if r["status"] != "ok":
            continue
        snap = f.with_suffix(".npz")
        if digest(snap) != r["snapshot"]:
            raise ValueError("different snapshot")
        with np.load(snap, allow_pickle=False) as z:
            row = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
        if not np.array_equal(row["cls_kind"] == 17, r["take"]) or not np.allclose(
            row["logits"], r["scores"], atol=5e-5, rtol=0
        ):
            raise ValueError("changed legal options")
        data.append((r, row))
    if len(data) != expected["heroes"][h]["n"]:
        raise ValueError("missing panel row")
    return data


def actor(k):
    a = ARMS[k]
    n = read_net(folder(a))
    n.mode = a.mode
    n.edges.mul_(a.graph)
    return n


@torch.no_grad()
def predict(n, data):
    out = []
    for i in range(0, len(data), 32):
        b, e, _, m = batch([r for _, r in data[i : i + 32]])
        z, raw = policy(n, b, e, "split")
        skip = (b.cls_kind == 18) & m
        p = z.masked_fill(~m, -1e7).softmax(1)
        ref = raw.masked_fill(~m, -1e7).softmax(1)
        if not torch.allclose(p[skip], ref[skip], atol=1e-6, rtol=0):
            raise ValueError("skip shifted with graph")
        out.extend(a[mask].double().numpy() for a, mask in zip(p, m, strict=True))
    return out


def trajectory(data, live):
    out = {}
    for arm in KEYS:
        out[arm] = {}
        for i in SAVES:
            d = home(arm) / f"step{i}"
            if live and not (d / "scratch.pt").exists():
                continue
            pr = predict(read_net(d), data)
            skip = [
                float(p[~np.asarray(r["take"])].item())
                for (r, _), p in zip(data, pr, strict=True)
            ]
            out[arm][str(i)] = {
                "skip": paired(skip),
                "rare": sum(x < 0.01 for x in skip),
                "n": len(skip),
            }
    return out


def sample(k, h, s, run=settings):
    with TemporaryDirectory() as temp:
        file = Path(temp) / "steps"
        cmd, env = run(k, h, s, False)
        if cmd[5] != "cal":
            raise ValueError("requires sampled policies")
        cmd[5:7] = ["trace-cal", file]
        g = json.loads(execute(cmd, env).stdout)
        combat = {b[0]: b[5] for b in g["probes51"]}
        draft = {b[0]: b[4] for b in g["kg"]}
        for row in decode(file):
            if row["n_classes"] < 2:
                continue
            idx = row["index"]
            if row["is_combat"]:
                edges = np.zeros((row["n_classes"], 10), np.float32)
                if k not in ("naked", "control"):
                    edges[:, 0] = offset(combat.pop(idx))
                row["edge"] = edges
                group = "combat"
            elif row["dtype"] == 10:
                row["edge"] = draft[idx]
                group = "draft"
            else:
                group = "other"
            yield group, row
        if combat:
            raise ValueError("unverified combat offsets")


def validate(k):
    n = actor(k)
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in range(194900000, 194900006):
            for tag, r in sample(k, h, s, run=settings):
                groups[tag].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            tag: check(lambda b, e: policy(n, b, e, "split")[0], rs)
            for tag, rs in groups.items()
        },
    }


def assess(data):
    probs = {k: predict(actor(k), data) for k in ARMS}
    selections = {k: [] for k in probs}
    shifts = {k: [] for k in probs if k != "strict"}
    graph = []
    for i, (r, _) in enumerate(data):
        take = np.array(r["take"])
        y = np.array(r["returns"])[:, :, :2]
        full, ref = probs["full"][i], probs["strict"][i]
        if not np.allclose(
            full,
            torch.tensor(r["scores"], dtype=torch.double).softmax(0).numpy(),
            atol=5e-6,
            rtol=0,
        ):
            raise ValueError("prediction mismatch")
        high = take & (
            np.asarray(r["bias"]) >= np.max(np.asarray(r["bias"])[take]) - 1e-7
        )

        def mass(k, i=i, high=high, take=take):
            v = probs[k][i]
            return float(v[high].sum() / v[take].sum())

        graph.append(
            {
                "instant": mass("full") - mass("off"),
                "retained": mass("off") - mass("bare"),
            }
        )
        for k, rows in selections.items():
            p = probs[k][i]
            rows.append(skip_gap(take, y[:, :, 1], p))
            if k == "strict":
                continue
            delta = diff(p, ref, y.mean(2))
            # Swap order symmetrically. Isolate changing the coarse decision.
            old_skip = ref[~take].item()
            new_skip = p[~take].item()
            score = y[:, :, 1].mean(0)
            a = ref[take] / ref[take].sum()
            b = p[take] / p[take].sum()
            gate = (new_skip - old_skip) * (
                score[~take].item() - (a + b) @ score[take] / 2
            )
            rank = (1 - (new_skip + old_skip) / 2) * ((b - a) @ score[take])
            if abs(gate + rank - (p - ref) @ score) > 1e-6:
                raise ValueError("decomposition")
            delta.update(
                skip=new_skip - old_skip, gate=gate, rank=rank, joy=gate + rank
            )
            shifts[k].append(delta)
    # Compare all policies under the same subset definition. Use Full's take mixture.
    strata = np.array([r["vs_policy"] for r in selections["full"]])
    up = (strata > 1e-8).all(1)
    down = (strata < -1e-8).all(1)
    fixed = {}
    for k, v in selections.items():
        p = np.array([r["probability"] for r in v])
        fixed[k] = {
            "up": paired(p[up]) if up.any() else None,
            "down": paired(p[down]) if down.any() else None,
        }
    return {
        "n": len(data),
        "timeline": trajectory(data, False),
        "graph": summarize(graph),
        "effects": {k: summarize(x) for k, x in shifts.items()},
        "fixed": fixed,
        "gap": skip_report(selections["full"]),
    }


def main(live):
    torch.set_num_threads(1)
    if live:
        for h in HEROES:
            for arm, z in trajectory(panel(h, True), True).items():
                print(h, arm, [(k, round(100 * r["skip"][0], 3)) for k, r in z.items()])
        return
    ref = Path("results/graph77-panel.json")
    if json.loads(ref.read_text())["source"]["actor"] != stamp("full"):
        raise ValueError("stale panel")
    result = {
        "code": digest(Path(__file__)),
        "panel": digest(ref),
        "parity": {k: validate(k) for k in ARMS},
        "heroes": {h: assess(panel(h)) for h in HEROES},
    }
    Path("results/graph77-audit.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] == ["live"])
