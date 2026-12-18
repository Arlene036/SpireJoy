"""Compare identical menus. Transplant only the graph-side history for a separate test."""

import sys
import time
from pathlib import Path

import numpy as np

from g4_probe import movement
from g6_probe import complete, conditional
from g7_probe import check_live, network, prepare, scores
from g8_collect import ARMS, OUT, ROLES, ROOT, TEST, write
from g8_eval import KEYS
from g8_fit import apply, factor
from g8_run import BIN, label_for, policy
from kg_monitor import contexts
from kg_panel import fixed

DEST = Path("results/graph8-probe.json")


def projection(key):
    import torch

    r = policy(key)
    net, w = network(label_for(key))
    if w.tolist() != r["projection"]:
        raise ValueError("wrong projection")
    gate = torch.tensor(r.get("gate", [0.0] * 20))
    if key != "start":
        saved = torch.load(
            ROOT / label_for(key) / "joint.pt", weights_only=True, map_location="cpu"
        )
        if not torch.equal(saved["gate"], gate):
            raise ValueError("wrong gate")
    return net, w, gate


def isolate(z, pairs, disabled):
    best = z.argmax(1)
    a, b, u, v = np.asarray(pairs).T
    if disabled and not np.allclose(z[a], z[b], atol=1e-4, rtol=0):
        raise ValueError("non-graph tensors changed")
    m = z[a, u] - z[a, v] - z[b, u] + z[b, v]
    return {
        **conditional(z, pairs),
        "positive": int((m > 1e-4).sum()),
        "negative": int((m < -1e-4).sum()),
        "changed": int((best[a] != best[b]).sum()),
        "reversed": int(((best[a] == v) & (best[b] == u)).sum()),
    }


def wait(paths):
    if "--follow" in sys.argv:
        for _ in range(1800):
            if all(p.exists() for p in paths):
                return
            time.sleep(1)


def run():
    import torch

    torch.set_num_threads(2)
    meta, ix, pairs = contexts()
    rows = list(fixed())
    n = len(rows)
    k = np.stack([v for _, v in meta])
    full = complete(rows, ix, pairs, k)
    for h in ROLES:
        for i, j, _, _ in pairs[h]:
            meta[j] = meta[i]
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(full, meta, strict=True)
    ]
    clean = prepare(meta, menus, False)
    rotated = prepare(meta, menus, True)
    wait([ROOT / label / "summary.json" for label in [*ARMS.values(), "ramp8"]])
    pred = {}
    out = {h: {} for h in ROLES}
    gains = np.zeros_like(k, dtype=float)
    for key in (*KEYS, "gate_low", "flat", "misplaced", "ramp_at4", "ramp_wrong"):
        arm = key if key in KEYS else ("ramp" if key.startswith("ramp") else "gate")
        net, w, gate = projection(arm)
        if key == "flat":
            gate.zero_()
        scale = 2.0 if key == "gate_low" else policy(arm)["scale"]
        if key == "ramp_at4":
            scale = 4.0
        if key == "gate":
            for b in clean[0]:
                gains[b["ids"]] = torch.where(
                    b["graph"].any(-1), scale * factor(b, gate), 0.0
                ).numpy()
        z = np.stack(
            scores(
                rotated if key in ("misplaced", "ramp_wrong") else clean,
                net,
                w,
                scale,
                adapt=lambda b, w, s, gate=gate: apply(b, w, gate, s),
            )
        )
        pred[key] = z[:n]
        for h in ROLES:
            out[h][key] = {"isolated": isolate(z, pairs[h], scale == 0)}
    np.savez_compressed(OUT / "fixed.npz", **pred, gain=gains[:n])
    for h, idx in ix.items():
        for key, z in pred.items():
            for baseline in (
                "gate_off",
                "gate",
                "off",
                "joy",
                "start",
                "ramp",
                "ramp_off",
                "boost",
            ):
                out[h][key][baseline] = movement(pred[baseline][idx], z[idx], k[idx])
        print(h, out[h]["gate"], flush=True)
    verify = {}
    for arm in ["gate", "boost", "ramp"]:
        wait([OUT / arm / f"{h}-{TEST[0]}.gz" for h in ROLES])
        gate = projection(arm)[2]
        runtime = (OUT, TEST[0], BIN, label_for(arm), policy(arm))
        verify[arm] = {
            h: check_live(
                arm,
                h,
                runtime=runtime,
                adapt=lambda b, w, s, gate=gate: apply(b, w, gate, s),
            )
            for h in ROLES
        }
    print(verify, flush=True)
    write(DEST, {"roles": out, "verified": verify})


if __name__ == "__main__":
    run()
