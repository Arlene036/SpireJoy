"""Measure take versus skip on untouched menus. Select menus without their two test streams."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g57_validate import check
from g65_panel import paired
from g69_policy import policy
from g73_probe import diff, summarize
from g73_rare import skip_gap, skip_report
from g81_gate import predict, sample
from g83_train import SAVES, read_net
from g84_panel import COUNT, ROOT, START
from g84_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest


def panel(h):
    ref = Path("results/graph84-panel.json")
    root = ROOT
    start = START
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


def validate(k):
    n = actor(k)
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in range(209900000, 209900006):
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
    unassisted = []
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
        on = probs["off"][i]
        prior = probs["control"][i]
        item = diff(on, prior, y.mean(2))
        item.update(
            joy=float((on - prior) @ y[:, :, 1].mean(0)),
            skip=float((on - prior)[~take].sum()),
            changed=float(on.argmax() != prior.argmax()),
            card_changed=float(on[take].argmax() != prior[take].argmax()),
            top_mass=mass("off") - mass("control") if not high[take].all() else None,
        )
        unassisted.append(item)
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
        "no_graph": summarize(unassisted),
        "effects": {k: summarize(x) for k, x in shifts.items()},
        "fixed": fixed,
        "gap": skip_report(selections["full"]),
    }


def main(live):
    torch.set_num_threads(1)
    if live:
        for h in HEROES:
            for arm, z in trajectory(panel(h), True).items():
                print(h, arm, [(k, round(100 * r["skip"][0], 3)) for k, r in z.items()])
        return
    ref = Path("results/graph84-panel.json")
    if json.loads(ref.read_text())["source"]["actor"] != stamp("full"):
        raise ValueError("stale panel")
    result = {
        "code": digest(Path(__file__)),
        "panel": digest(ref),
        "parity": {k: validate(k) for k in ARMS},
        "heroes": {h: assess(panel(h)) for h in HEROES},
    }
    Path("results/graph84-audit.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] == ["live"])
