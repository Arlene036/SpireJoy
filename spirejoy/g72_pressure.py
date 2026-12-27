"""Post-hoc draft diagnostics on two independent streams per held menu.

Use separate logit coordinates (gate log-odds, conditional card logits) and
projected scores. Do not interpret the derivative as an actual optimizer step.
"""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g57_context import soft
from g65_panel import paired
from g71_signal import matched_returns
from g72_panel import COUNT, ROOT, START
from g72_play import stamp
from v8_collect import digest


def components(p, take, y):
    """Return per-stream gradients of expected value at independent logits."""
    p = np.asarray(p, dtype=float)
    take = np.asarray(take, dtype=bool)
    y = np.asarray(y, dtype=float)
    if (
        p.ndim != 1
        or take.shape != p.shape
        or y.shape != (2, len(p))
        or not np.isclose(p.sum(), 1)
        or np.any(p < 0)
        or not np.isfinite(y).all()
        or (~take).sum() != 1
        or take.sum() < 2
        or not p[take].sum()
    ):
        raise ValueError("one skip and at least two card options required")
    skip = p[~take].item()
    q = p[take] / p[take].sum()
    card_y = y[:, take]
    advantage = y[:, ~take].ravel() - card_y @ q
    gate = skip * (1 - skip) * advantage
    rank = (1 - skip) * q * (card_y - (card_y @ q)[:, None])
    return advantage, gate, rank


def diagnose(r):
    take = np.array(r["take"], dtype=bool)
    p = soft(np.array(r["scores"]))
    returns = matched_returns(r)
    y = returns[:, :, :2].mean(2)
    advantage, gate, rank = components(p, take, y)
    u = take.astype(float) / take.sum()
    u[~take] = 1
    _, _, neutral_rank = components(u / 2, take, y)
    _, _, flat_rank = components(
        p[~take].item() * (~take) + p[take].sum() * take / take.sum(), take, y
    )

    def similarity(a):
        norms = np.linalg.norm(a, axis=1)
        if min(norms) < 1e-12:
            return None
        return float(a[0] @ a[1] / np.prod(norms))

    strongest = np.min(y[:, :, None] - y[:, None, :], axis=0)
    # Only compare actions to the current most probable action. A diagnostic,
    # never a label. Avoid counting joint ties.
    better = strongest[:, p.argmax()] > 1e-8
    return {
        "skip": float(p[~take].item()),
        "low_skip": int(p[~take].item() < 0.01),
        "low_card": int(np.any(p[take] < 0.01)),
        "both_skip": int(np.all(advantage > 1e-8)),
        "both_take": int(np.all(advantage < -1e-8)),
        "better": int(better.any()),
        "better_low": int((better & (p < 0.01)).any()),
        "better_low_card": int((better & (p < 0.01) & take).any()),
        "gate": float(np.abs(gate).mean()),
        "gate_half": float(np.abs(advantage).mean() / 4),
        "gate_scale": float(4 * p[take].sum() * p[~take].item()),
        "rank": float(np.linalg.norm(rank, axis=1).mean()),
        "rank_uniform": float(np.linalg.norm(flat_rank, axis=1).mean()),
        "rank_cos": similarity(rank),
        "uniform_cos": similarity(neutral_rank),
    }


def main():
    ref = Path("results/graph72-panel.json")
    panel = json.loads(ref.read_text())
    src = stamp("full")
    out = {"code": digest(Path(__file__)), "panel": digest(ref), "heroes": {}}
    for h in HEROES:
        rows = []
        for s in range(START, START + COUNT):
            r = json.loads((ROOT / f"{h}-{s}.json").read_text())
            if (r["hero"], r["opening"], r["source"]["actor"]) != (h, s, src):
                raise ValueError("wrong menu")
            if r["status"] == "ok":
                rows.append(diagnose(r))
        if not rows or len(rows) != panel["heroes"][h]["n"]:
            raise ValueError("wrong panel size")
        out["heroes"][h] = report = {"n": len(rows)}
        for key in rows[0]:
            v = [r[key] for r in rows if r[key] is not None]
            if key.startswith(("low_", "both_", "better")):
                report[key] = sum(v)
            else:
                report[key] = {"n": len(v), "interval": paired(v) if v else None}
    Path("results/graph72-pressure.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
