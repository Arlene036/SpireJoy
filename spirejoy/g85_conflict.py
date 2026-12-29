"""Separate graph preference, policy resistance and continuation value on fixed menus."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g73_probe import summarize
from g81_gate import predict
from g85_audit import PANEL_FILE, actor, panel
from g85_eval import file, read
from g85_play import stamp
from v8_collect import digest

RAW = ("base_raw", "strict_raw", "full_raw", "rank_raw", "flat_raw", "late_raw")
T = 0.35


def measurements(bias, returns, prob):
    """Higher graph bias minus lower on every distinguishable pair of cards."""
    b = np.array(bias)
    y = np.asarray(returns)
    i, j = np.where(b[:, None] > b[None, :] + 1e-6)
    if not len(i):
        return None
    observed = y[:, i] - y[:, j]
    stable = (observed[0] * observed[1] > 0) & (np.abs(observed).min(0) > 1e-8)
    gaps = {}
    out = {
        "pairs": len(i),
        "stable": int(stable.sum()),
        "graph_agree": float(np.mean(observed[0, stable] > 0))
        if stable.any()
        else None,
        "graph_return": float(observed.mean()),
    }
    for k, x in prob.items():
        if not np.all(np.isfinite(x)) or min(x) <= 0:
            raise ValueError("unusable probabilities")
        gaps[k] = T * (np.log(x[i]) - np.log(x[j]))
        out[k + "_opposed"] = float((gaps[k] < -1e-6).mean())
        if k.endswith("_raw"):
            out[k + "_gap"] = float(gaps[k].mean())
    for k, scale in (("rank", 1), ("boost", 4)):
        if not np.allclose(
            gaps[k], gaps["rank_raw"] + scale * (b[i] - b[j]), atol=1e-5, rtol=0
        ):
            raise ValueError("card log odds disagree with graph")
        a, c = prob[k].argmax(), prob["rank_raw"].argmax()
        out[k + "_changed"] = int(a != c)
        out[k + "_switch_gain"] = float((y[:, a] - y[:, c]).mean()) if a != c else None
    for k in ("rank_raw", "flat_raw", "strict_raw", "late_raw", "full_raw"):
        out[k + "_shift"] = float((gaps[k] - gaps["base_raw"]).mean())
    out["rank_flat"] = float((gaps["rank_raw"] - gaps["flat_raw"]).mean())
    return out


def analyze(data):
    preds = {k: predict(actor(k), data) for k in (*RAW, "rank", "boost")}
    rows = []
    for idx, (r, _) in enumerate(data):
        m = np.asarray(r["take"])
        y = np.asarray(r["returns"])[:, m, :2].mean(2)
        item = measurements(
            np.asarray(r["bias"])[m], y, {k: v[idx][m] for k, v in preds.items()}
        )
        if item is not None:
            rows.append(item)
    return {
        "total": len(data),
        "eligible": len(rows),
        "stats": summarize(rows) if rows else {},
    }


def coverage(records, graph):
    """Rebuild gap and supply from the simulator vocabulary before looking at logits."""
    groups = graph["sources"]
    targets = graph["targets"]
    result = defaultdict(Counter)
    for r in records:
        for (act, f, offers, _, i), (at, deck, _, _, edges, _) in zip(
            r["picks"], r["context57"], strict=True
        ):
            if at != i:
                raise ValueError("wrong menu")
            names = [targets.get(str(cid)) for kind, cid in offers if kind == 17]
            if len(names) < 2:
                continue
            incoming = [g for k in set(deck) for g in groups.get(k, [])]
            computed = []
            for t in names:
                gaps = [1 / (1 + sum(d in g for d in deck)) for g in incoming if t in g]
                counts = [sum(d in g for d in deck) for g in groups.get(t, [])]
                n = max(counts, default=0)
                computed.append([max(gaps, default=0.0), n / (n + 2)])
            e = np.array(edges)[[k == 17 for k, _ in offers]]
            if not np.allclose(e[:, [0, 4]], computed, atol=2e-6, rtol=0):
                raise ValueError("graph features disagree with recorded game")
            varied = np.ptp(e @ COEFS["strong"]) > 1e-6
            for key in ("all", "early" if f <= 5 else "later"):
                result[key].update(
                    menus=1,
                    cards=len(names),
                    unmapped=names.count(None),
                    varied=int(varied),
                    empty=int(not e.any()),
                    known_empty=int(None not in names and not e.any()),
                    nonzero_tie=int(e.any() and not varied),
                    no_source=int(not incoming),
                )
    return result


def main():
    torch.set_num_threads(1)
    graph = Path("runs/g39/fast/build/examples/solo.json")
    lex = json.loads(graph.read_text())
    result = {
        "lexicon": digest(graph),
        "data": digest(file("rank")),
        "full_data": digest(file("full")),
        "comparison": {h: coverage(rs, lex) for h, rs in read("full").items()},
        "coverage": {h: coverage(rs, lex) for h, rs in read("rank").items()},
        "source": digest(Path(__file__)),
        "panel": digest(PANEL_FILE),
        "actors": {
            k: stamp(k)
            for k in ("base", "strict", "full", "flat", "rank", "late", "boost")
        },
        "heroes": {h: analyze(panel(h)) for h in HEROES},
    }
    Path("results/graph85-conflict.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
