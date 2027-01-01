"""Policy-only changes, on fixed menus, with continuation samples held constant."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import g129_bank as bank
import g130_play as play
from g26_eval import encode
from g76_train import read_net
from g120_fit import conflict, estimates
from g128_train import logits, unpack
from g129_objective import targets
from g129_train import cache
from g130_train import OUT, bare
from v8_collect import digest

ACTORS = ("parent", *play.NEW)
PAIR = (
    ("direct", "fused"),
    ("dense", "direct"),
    ("dense", "progress"),
    ("dense", "parent"),
)


def metrics(p, ref, target, q, ends):
    clipped = np.log(p.clip(1e-35))
    return {
        "kl": float(target @ (np.log(target.clip(1e-35)) - clipped)),
        "sharp": int(p.max() >= 0.995),
        "end": float(p[ends].sum()),
        "switch": int(p.argmax() != ref.argmax()),
        "entropy": float(-p @ clipped),
        "value": float((p - ref) @ q[:, 1]),
        "progress": float((p - ref) @ q[:, 0]),
    }


def evaluate(r, probs, scales):
    combat = r["tag"] == "combat"
    n = r["n_classes"]
    full = {k: p[:n] for k, p in probs.items()}
    old = full["parent"]
    if not np.allclose(old, r["prob"], atol=5e-5) or any(
        not np.isclose(t.sum(), 1.0) for t in full.values()
    ):
        raise ValueError("changed menus")
    y = targets(r["q"], old, scales)["joint"]
    q = r["q"].mean(0)
    win = q[:, 1].argmax()
    mask = r["cls_kind"] == 17
    end = r["cls_kind"] == 3
    if not combat:
        if any(
            not np.allclose(full["dense"][~mask], full[name][~mask], atol=3e-6, rtol=0)
            for name in ("dense0", "dense4")
        ):
            raise ValueError("graph affected skip")
        if any(
            not np.allclose(full["dense"], full[k], atol=1e-7)
            for k in ("fused", "direct")
        ):
            raise ValueError("different build changes")
    rare = bool(old[win] < 0.01 and np.sum(q[win, 1] - q[:, 1] < 1e-8) == 1)
    record = {"rare": int(rare), "rare_target": int(rare and y.argmax() == win)}
    for suffix in ("", "0"):
        for k in ACTORS:
            key = k + suffix
            for m, x in metrics(full[key], full["parent" + suffix], y, q, end).items():
                record[key + "/" + m] = x
            record[key + "/rare_best"] = int(rare and full[key].argmax() == win)
        for a, b in PAIR:
            for m in ("value", "end", "progress", "kl"):
                record[f"{a}-{b}{suffix}/{m}"] = (
                    record[a + suffix + "/" + m] - record[b + suffix + "/" + m]
                )
    if combat:
        return record, None
    for name, a, b in (("graph", "dense", "dense0"), ("boost", "dense4", "dense")):
        record[name + "/value"] = float((full[a] - full[b]) @ q[:, 1])
        record[name + "/switch"] = int(full[a].argmax() != full[b].argmax())
    return record, conflict(
        mask, old, full["dense"], full["parent0"], full["dense0"], q[:, 1]
    )


def analyze(items, nets, scales):
    combat = items[0]["tag"] == "combat"
    seen = []
    active = []
    for i in range(0, len(items), 32):
        batch = items[i : i + 32]
        args, _, pad = unpack([r["case"] for r in batch])

        def predict(z, mask=pad):
            return z.masked_fill(mask, -1e7).double().softmax(1).numpy()

        dist = {}
        for k, net in nets.items():
            dist[k] = predict(logits(net, *args, combat))
            if combat:
                dist[k + "0"] = predict(bare(net, args))
            else:
                dist[k + "0"] = predict(
                    logits(net, *args[:-1], torch.zeros_like(args[-1]), False)
                )
                if k == "dense":
                    dist[k + "4"] = predict(
                        logits(net, *args[:-1], args[-1] * 4.0, False)
                    )
        for j, r in enumerate(batch):
            rec, edges = evaluate(r, {k: v[j] for k, v in dist.items()}, scales)
            seen.append(rec)
            if edges:
                active.append(edges)
    return {"full": estimates(seen), "active": estimates(active)}


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    trained = json.loads(OUT.read_text())
    nets = {k: read_net(play.folder(play.ARMS[k])) for k in ACTORS}
    doc = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                OUT,
                "g130_diagnostics.py",
                "g120_fit.py",
                "g65_panel.py",
                bank.mark("hold"),
                bank.mark("train"),
                *(play.folder(play.ARMS[k]) / "scratch.pt" for k in ACTORS),
            )
        }
    }
    for split in ("hold", "train"):
        rows = cache(bank.records(split), nets["parent"], Counter())
        doc[split] = {}
        for key, v in rows.items():
            stat = analyze(v, nets, trained["fork"]["groups"][key]["scales"])
            doc[split][key] = stat
            x = stat["full"]["metrics"]
            print(
                split,
                key,
                {
                    k: round(x[k][0], 5)
                    for k in (
                        "fused0/end",
                        "direct0/end",
                        "dense0/end",
                        "dense-parent0/value",
                        "dense-parent/value",
                        "dense-parent/kl",
                    )
                },
                flush=True,
            )
    Path("results/graph130-diagnostics.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
