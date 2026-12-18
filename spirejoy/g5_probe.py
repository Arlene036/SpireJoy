"""Read-only fixed states. Compare the network, the guide and a broken guide."""

import json
from pathlib import Path

import numpy as np

from g4_probe import movement, response
from g5_run import NAMES, OUT, offsets
from kg_fit import parent
from kg_monitor import instruments, probabilities
from kg_panel import fixed
from kg_run import ROLES, ROOT, digest, inputs, weights, write

PROBE = Path("results/graph5-probe.json")
LABELS = ("edgeplain", "edgewin", *NAMES.values())


def shifted(z, d):
    # Match greedy evaluation. Compare the three cards with skip held fixed.
    y = np.asarray(z, dtype=float) + d
    y[:, :3] += (z[:, :3].max(1) - y[:, :3].max(1))[:, None]
    if np.any((z.argmax(1) == 3) != (y.argmax(1) == 3)):
        raise ValueError("changed skip")
    return y


def stats(z, before, k):
    result = movement(before, z, k)
    valid = np.ptp(k[:, :3], axis=1) > 1e-6

    def score(a):
        return (probabilities(a[:, :3]) * k[:, :3]).sum(1)[valid]

    result["informative"] = int(sum(valid))
    result["conditional_delta"] = float((score(z) - score(before)).mean())
    return result


def run():
    import torch

    fn, indices, pairs, k, raw = instruments()
    rows = list(fixed())
    n = len(rows)
    graph = inputs()
    act = np.array([x["act"] for _, _, _, x, _, _ in rows])
    if n != sum(map(len, indices.values())):
        raise ValueError("unmatched menus")
    combined = np.array(
        [offsets(d, x["opts"], graph, x["act"], "both") for _, _, _, x, d, _ in rows]
    )
    scale = 8 - 2 * act[:, None]
    guide = combined / scale
    forward = k[:n]
    net = parent()
    if abs(fn(net)[:n] - raw[:n]).max() > 0.003:
        raise ValueError("panel replay failed")
    ref = None
    out = {}
    for name in LABELS:
        net.load_state_dict(
            torch.load(ROOT / name / "joint.pt", map_location="cpu", weights_only=True)[
                "model"
            ]
        )
        for i, path in enumerate(weights(name)):
            test = OUT / f"align-{i}.e2ew"
            net.export(test, i == 1, name, draft=i == 2)
            if digest(test) != digest(path):
                raise ValueError("export mismatch")
            test.unlink()
        z = fn(net)
        np.save(OUT / f"{name}.npy", z[:n])
        if ref is None:
            ref = z
        group = out[name] = {}
        for h in ROLES:
            ix = np.array(indices[h])
            r = group[h] = {"contexts": response(z - ref, k, pairs[h]), "baselines": {}}
            for a in range(4):
                j = ix if a == 0 else ix[act[ix] == a]
                changes = r["baselines"][str(a)] = {
                    "learned": stats(z[j], ref[j], guide[j]),
                    "direct": {},
                }
                for label, delta in (
                    ("constant3", forward * 3),
                    ("forward", forward * scale),
                    ("both", combined),
                    ("both_x1.5", combined * 1.5),
                    ("both_x2", combined * 2),
                ):
                    new = shifted(z[j], delta[j])
                    changes["direct"][label] = stats(new, z[j], guide[j])
        print(
            name,
            [(h, group[h]["baselines"]["0"]["learned"]) for h in ROLES],
            flush=True,
        )
    write(PROBE, out)
    if not json.loads(PROBE.read_text()):
        raise ValueError("no probe")


if __name__ == "__main__":
    run()
