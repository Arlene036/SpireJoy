"""Exploratory split of the primary low-probability contrast into skip and cards."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g65_panel import paired
from g68_audit import load
from g69_policy import policy
from g73_panel import COUNT, ROOT, START
from g73_play import ARMS, stamp
from g73_probe import infer
from v8_collect import digest


def split(take, values, p, q):
    take = np.array(take, dtype=bool)
    if (
        take.shape != p.shape
        or q.shape != p.shape
        or values.shape != (2, len(q))
        or (~take).sum() != 1
        or take.sum() < 2
    ):
        raise ValueError("expected cards and a single legal skip")
    advantage = values - values[:, [q.argmax()]]
    out = {"all_skip": (p - q)[~take].item()}
    for kind, good in (
        ("better", (advantage > 1e-8).all(0)),
        ("worse", (advantage < -1e-8).all(0)),
    ):
        mask = (q < 0.01) & good
        for key, part in (("skip", ~take), ("cards", take)):
            idx = mask & part
            out[kind + "_" + key] = [
                float(q[idx].sum()),
                float(p[idx].sum()),
                int(idx.sum()),
            ]
    return out


@torch.no_grad()
def timeline(xs):
    result = {}
    for stage in (
        "full/step0",
        "full/step16",
        "full/step64",
        "bare/step16",
        "bare/step64",
        "full/step96",
        "mean/step96",
    ):
        root = Path("runs/g73" if stage.endswith("96") else "runs/g66") / stage
        model = load(root)
        raw = []
        added = []
        for i in range(0, len(xs), 32):
            b, e, _, m = batch(xs[i : i + 32])
            skip = m & (b.cls_kind == 18)
            if not torch.all(skip.sum(1) == 1):
                raise ValueError("missing skip")
            old, z = policy(model, b, e, "old")
            projected, _ = policy(model, b, e, "split")

            def probs(v, mask=m, idx=skip):
                return v.masked_fill(~mask, -1e7).softmax(1)[idx]

            if not torch.allclose(probs(projected), probs(z), atol=1e-6):
                raise ValueError("conditional reranking changed skip")
            raw.extend(probs(z).tolist())
            added.extend(probs(old).tolist())
        result[stage] = {
            "model": digest(root / "scratch.pt"),
            "network": paired(raw),
            "additive": paired(added),
            "rare": sum(x < 0.01 for x in raw),
        }
    return result


def skip_gap(take, values, p):
    """Pure J after changing just the reward decision and continuing under Full."""
    take = np.array(take, dtype=bool)
    if (
        values.shape != (2, len(p))
        or take.shape != p.shape
        or (~take).sum() != 1
        or take.sum() < 2
        or p[take].sum() <= 0
    ):
        raise ValueError("invalid menu for skip test")
    u = values[:, take]
    v = values[:, ~take].reshape(2)
    return {
        "vs_policy": v - u @ (p[take] / p[take].sum()),
        "vs_uniform": v - u.mean(1),
        "vs_best": v - u.max(1),
        "vs_worst": v - u.min(1),
        "probability": float(p[~take].sum()),
    }


def skip_report(items):
    out = {}
    probs = np.array([r["probability"] for r in items])
    for k in ("vs_policy", "vs_uniform", "vs_best", "vs_worst"):
        diffs = np.array([r[k] for r in items])
        pos = (diffs > 1e-8).all(1)
        neg = (diffs < -1e-8).all(1)
        out[k] = {
            "diff": paired(diffs.mean(1)),
            "pos": int(pos.sum()),
            "neg": int(neg.sum()),
            "skip_pos": paired(probs[pos]) if pos.any() else None,
            "skip_neg": paired(probs[neg]) if neg.any() else None,
        }
    return out


def investigate(h, source, ref):
    rows = []
    xs = []
    for s in range(START, START + COUNT):
        f = ROOT / f"{h}-{s}.json"
        r = json.loads(f.read_text())
        if r["source"] != source or r["opening"] != s or r["hero"] != h:
            raise ValueError("wrong panel")
        if r["status"] != "ok":
            continue
        npz = f.with_suffix(".npz")
        if digest(npz) != r["snapshot"]:
            raise ValueError("snapshot mismatch")
        with np.load(npz, allow_pickle=False) as z:
            xs.append({k: v.item() if v.ndim == 0 else v for k, v in z.items()})
        rows.append(r)
    probs = [infer(ARMS[k], xs) for k in ("full", "mean")]
    estimates = [
        split(r["take"], np.array(r["returns"])[:, :, :2].mean(2), p, q)
        for r, p, q in zip(rows, *probs, strict=True)
    ]
    gaps = [
        skip_gap(r["take"], np.array(r["returns"])[:, :, 1], p)
        for r, p in zip(rows, probs[0], strict=True)
    ]
    return {
        **summarize(estimates, ref),
        "stages": timeline(xs),
        "gaps": skip_report(gaps),
    }


def summarize(rows, ref):
    if len(rows) != ref["tv"]["n"]:
        raise ValueError("sample mismatch")
    result = {"all_skip": paired([r["all_skip"] for r in rows])}
    for kind in ("better", "worse"):
        total = np.zeros(len(rows))
        for key in ("cards", "skip"):
            field = kind + "_" + key
            before, after, n = np.array([r[field] for r in rows]).T
            delta = after - before
            total += delta
            used = n > 0
            result[field] = {
                "menus": int(used.sum()),
                "options": int(n.sum()),
                "ref": float(before[used].mean()) if used.any() else None,
                "full": float(after[used].mean()) if used.any() else None,
                "difference": paired(delta[used]) if used.any() else None,
                "contribution": float(delta.sum() / ref[kind]["n"])
                if ref[kind]["n"]
                else None,
            }
        if not np.isclose(total.mean(), ref[kind + "_total"]["interval"][0], atol=1e-8):
            raise ValueError("split failed to add up")
    return result


def main():
    torch.set_num_threads(1)
    panel = Path("results/graph73-panel.json")
    path = Path("results/graph73-probe.json")
    check = json.loads(path.read_text())
    src = json.loads(panel.read_text())["source"]
    if (
        digest(panel) != check["panel"]
        or src["actor"] != stamp("full")
        or stamp("mean")["source"] != check["models"]["mean"]
    ):
        raise ValueError("unpaired panel")
    out = {
        "code": digest(Path(__file__)),
        "probe": digest(path),
        "heroes": {
            h: investigate(h, src, check["heroes"][h]["effects"]["full-mean"])
            for h in HEROES
        },
    }
    Path("results/graph73-rare.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
