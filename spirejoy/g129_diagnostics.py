"""Separate alternative support, out-of-stream replication and actual policy transfer."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import g129_bank as data
import g129_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g76_train import read_net
from g120_fit import conflict, estimates
from g128_train import logits, unpack
from g129_objective import distribution, reproducibility, targets
from g129_train import OUT, cache
from v8_collect import digest


def example(r, p, case):
    words = {i: name(t) for i, (kind, t) in vocab().items() if kind == "card"}
    cmd, env = data.previous.settings("joint", r["hero"], r["opening"], False)
    env.update(SPIRE_TRAIL54="1", SPIRE_STREAM="129010000")
    g = json.loads(execute(cmd, env).stdout)
    j = r["index"]
    _, floor, actions, _, _ = next(z for z in g["picks"] if z[4] == j)
    cards = next(z[1] for z in g["kg"] if z[0] == j)
    if [a[0] for a in actions] != list(r["cls_kind"]):
        raise ValueError("wrong replay")
    order = ("parent", "anchored", "joint0", "joint", "joint4")
    return {
        "hero": r["hero"],
        "case": case,
        "floor": floor,
        "cards": Counter(cards),
        "order": order,
        "options": [
            {
                "name": words[x] if t == 17 else "SKIP" if t == 18 else str(t),
                "probabilities": [float(p[a][i]) for a in order],
                "joint": float(r["q"][:, i, 1].mean()),
            }
            for i, (t, x) in enumerate(actions)
        ],
    }


def assess(r, p, scales):
    q = r["q"]
    old = p["parent"]
    goal = targets(q, old, scales)
    y = q[:, :, 1]
    v = y.mean(0)
    a, j, _ = distribution(y[:4], old, scales[1])
    hold = y[4:].mean(0)
    _, _, w = distribution(y, old, scales[1])
    best = v.argmax()
    rare = old[best] < 0.01 and ((v.max() - v) < 1e-8).sum() == 1
    low = old < 0.01
    info = {
        "support": float(w > 0),
        "weight": w,
        "first4_support": int(abs(j - a).sum() > 1e-8),
        "held_vs_parent": float((j - old) @ hold),
        "held_anchor_vs_parent": float((a - old) @ hold),
        "held_extra": float((j - a) @ hold),
        "held_rare_mass": float((j - a)[low].sum()),
        "held_progress_extra": float((j - a) @ q[4:, :, 0].mean(0)),
        "rare_unique": int(rare),
        "low_options": int(low.sum()),
        "concentrated": int(old.max() >= 0.995),
        "same": int(np.ptp(v) < 1e-8),
        "any_rare": int(low.any()),
    }
    for i, objective in enumerate(("plain", "weighted")):
        for measure, result in reproducibility(q[:, :, i], old).items():
            info[objective + "/" + measure] = result
    for k in play.TRAINED:
        t = goal[k]
        new = p[k]
        info.update(
            {
                k + "/" + key: z
                for key, z in {
                    "target_tv": float(abs(t - old).sum() / 2),
                    "tv": float(abs(new - old).sum() / 2),
                    "kl_gain": float(
                        t @ (np.log(new.clip(1e-35)) - np.log(old.clip(1e-35)))
                    ),
                    "top": int(old.argmax() != new.argmax()),
                    "progress": float((new - old) @ q[:, :, 0].mean(0)),
                    "value": float((new - old) @ v),
                    "rare_target": int(rare and best == t.argmax()),
                    "rare_top": int(rare and best == new.argmax()),
                    "rare_gain": float((new - old)[best]) if rare else 0.0,
                    "rare_up": int(rare and (new - old)[best] > 1e-8),
                    "tail_target": float((t - old)[low].sum()),
                    "tail_gain": float((new - old)[low].sum()),
                }.items()
            }
        )
    info["learned_extra"] = float((p["joint"] - p["anchored"]) @ v)
    for key in ("parent", "joint"):
        naked = p[key + "0"]
        fused = p[key]
        info[key + "/raw_rare"] = int(rare and naked[best] < 0.01)
        info[key + "/raw_top"] = int(rare and best == naked.argmax())
        info[key + "/prior_delta"] = float((fused - naked) @ v)
        info[key + "/prior_progress"] = float((fused - naked) @ q[:, :, 0].mean(0))
        info[key + "/prior_changed"] = int(fused.argmax() != naked.argmax())
        info[key + "/raw_concentrated"] = int(naked.max() >= 0.995)
        info[key + "/full_concentrated"] = int(fused.max() >= 0.995)
        if r["tag"] == "combat":
            for suffix in ("half", "warm"):
                alt = p[key + suffix]
                info[key + "/" + suffix + "_value"] = float((alt - fused) @ v)
                info[key + "/" + suffix + "_progress"] = float(
                    (alt - fused) @ q[:, :, 0].mean(0)
                )
                info[key + "/" + suffix + "_concentrated"] = int(alt.max() >= 0.995)
    info["raw_learned"] = float((p["joint0"] - p["parent0"]) @ v)
    info["raw_changed"] = int(p["joint0"].argmax() != p["parent0"].argmax())
    if r["tag"] == "combat":
        # sts2-e2e/src/contracts.rs. Decompose changes only after training.
        # Even when the network changes a lot, search can hide the change.
        kinds = np.asarray(r["cls_kind"])
        if not np.isin(kinds, [1, 2, 3, 4, 5]).all():
            raise ValueError("unexpected combat type")
        groups = {"end": kinds == 3, "card": kinds <= 2, "potion": kinds >= 4}
        for category, mask in groups.items():
            info[category + "/offered"] = int(mask.any())
            info[category + "/rare_best"] = int(rare and mask[best])
            for key in ("parent0", "parent", "joint0", "joint", "anchored", "survival"):
                info[category + "/" + key] = float(p[key][mask].sum())
            info[category + "/target"] = float(goal["joint"][mask].sum())
        return info, None
    mask = r["cls_kind"] == 17
    for key in ("joint", "parent"):
        if not np.allclose(p[key][~mask], p[key + "0"][~mask], atol=2e-6):
            raise ValueError("skip drift")
    if not np.allclose(p["joint"][~mask], p["joint4"][~mask], atol=2e-6):
        raise ValueError("strong graph skip drift")
    info.update(
        graph_changed=int(p["joint"].argmax() != p["joint0"].argmax()),
        strong_changed=int(p["joint"].argmax() != p["joint4"].argmax()),
        graph_gain=float((p["joint"] - p["joint0"]) @ v),
        strong_gain=float((p["joint4"] - p["joint"]) @ v),
    )
    return info, conflict(mask, old, p["joint"], p["parent0"], p["joint0"], v)


def analyze(items, scales, report_examples):
    combat = items[0]["tag"] == "combat"
    policy = {}
    configs = [(k, 1) for k in ("parent", *play.TRAINED)]
    if not combat:
        configs.extend([("parent", 0), ("joint", 0), ("joint", 4)])
    for k, gain in configs:
        key = k if gain == 1 else k + str(gain)
        net = read_net(play.folder(play.ARMS[k]))
        net.edges.mul_(gain)
        probs = []
        for i in range(0, len(items), 32):
            group = items[i : i + 32]
            args, _, pad = unpack([r["case"] for r in group])
            probs.extend(
                logits(net, *args, combat)
                .masked_fill(pad, -1e7)
                .double()
                .softmax(1)
                .numpy()
            )
        policy[key] = probs
    cells = []
    active = []
    cases = {"graph_changed": [], "joint/top": []}
    for i, r in enumerate(items):
        p = {k: v[i][: r["n_classes"]] for k, v in policy.items()}
        if not np.allclose(p["parent"], r["prob"], atol=5e-5):
            raise ValueError("parent drift")
        if combat:
            offset = np.asarray(r["case"][3][:, 0], dtype=np.float64) / 0.30
            for key in ("parent", "joint"):
                for suffix, ratio, temp in (
                    ("0", 1, 1),
                    ("half", 0.5, 1),
                    ("warm", 0, 1.5),
                ):
                    if p[key].min() <= 0:
                        raise ValueError("underflow")
                    v = (np.log(p[key]) - ratio * offset) / temp
                    prob = np.exp(v - v.max())
                    p[key + suffix] = prob / prob.sum()
        info, graph = assess(r, p, scales)
        cells.append(info)
        if graph:
            active.append(graph)
        if not combat and report_examples is not None:
            for key, bucket in cases.items():
                if info[key]:
                    alt = "parent" if key == "joint/top" else "joint0"
                    bucket.append((float(abs(p["joint"] - p[alt]).sum()), i, p))
    for k, candidates in cases.items():
        if candidates:
            _, i, p = sorted(candidates, key=lambda x: x[0])[len(candidates) // 2]
            report_examples.append(example(items[i], p, k))
    return {
        "all": estimates(cells),
        "active": estimates(active),
        "first4_supported": estimates(
            [
                {k: v for k, v in c.items() if k.startswith("held_")}
                for c in cells
                if c["first4_support"]
            ]
        ),
        "rare": estimates(
            [
                {k: v for k, v in c.items() if "/rare_" in k or "/raw_" in k}
                for c in cells
                if c["rare_unique"]
            ]
        ),
    }


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    fit = json.loads(OUT.read_text())
    ref = read_net(data.PARENT)
    files = [
        OUT,
        "g129_diagnostics.py",
        "g120_fit.py",
        "g65_panel.py",
        data.mark("hold"),
        data.mark("train"),
        *[play.folder(play.ARMS[k]) / "scratch.pt" for k in ("parent", *play.TRAINED)],
    ]
    doc = {
        "source": {str(f): digest(Path(f)) for f in files},
        "examples": [],
        "coverage": {},
    }
    for part in ("train", "hold"):
        rows = cache(data.records(part), ref, Counter())
        doc["coverage"][part] = json.loads(data.mark(part).read_text())["stats"]
        doc[part] = {
            k: analyze(
                v,
                fit["data"]["groups"][k]["scales"],
                doc["examples"] if part == "hold" else None,
            )
            for k, v in rows.items()
        }
    Path("results/graph129-diagnostics.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
