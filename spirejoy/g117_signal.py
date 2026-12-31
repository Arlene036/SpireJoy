"""Does training actually raise the relative likelihood of successful siblings?

Freeze parent actions, search offsets and observations. Evaluate mean log probability
per decision, separately on training starts and held replays. No labels are fed back.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g117_encounters import BASE, run
from g117_objective import decode_trial, tensors
from g117_play import ARMS, folder, stamp
from g117_replay import N, gather, measure
from v8_collect import digest

ACTORS = ("parent", "imitate", "rescue")


def trace(job):
    s, i, t = job
    if "file" in t:
        return list(decode_trial(t))
    with TemporaryDirectory(dir=BASE) as tmp:
        dst = Path(tmp) / "match.bin"
        g = run(s, 117200000 + i, dst=dst)
        if t != measure(s, g):
            raise ValueError("different held battle")
        offsets = [(p[0], p[5]) for p in g["probes51"] if p[1] == s["first"]]
        return list(
            decode_trial(dict(t, file=str(dst), data=digest(dst), offsets=offsets))
        )


@torch.no_grad()
def evaluate(rows, networks):
    merged = []
    for start in range(0, len(rows), 96):
        b, e, old, mask, bonus, actions, _ = tensors(
            [(r, d, 0.0) for r, d in rows[start : start + 96]]
        )
        terms = []
        for k, net in networks.items():
            logits = net(b, e) + bonus
            if k == "parent" and not (old[mask] - logits[mask]).abs().max() < 5e-4:
                raise ValueError("different behavior distribution")
            z = logits.masked_fill(~mask, -1e7).log_softmax(1)
            terms.append(z.gather(1, actions[:, None]))
        merged.append(torch.cat(terms, dim=1).numpy())
    return np.concatenate(merged, axis=0)


def gaps(clears, values):
    y = np.asarray(clears, bool)
    scores = np.asarray(values, dtype=float)
    if (
        y.shape != (N,)
        or scores.shape != (N, len(ACTORS))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("incomplete scores")
    if y.all() or not y.any():
        return None
    shift = scores[y].mean(0) - scores[~y].mean(0)
    return {
        "imitate_minus_parent": float(shift[1] - shift[0]),
        "rescue_minus_parent": float(shift[2] - shift[0]),
        "rescue_minus_imitate": float(shift[2] - shift[1]),
    }


def assess(nets, rows, workers):
    mixed = {}
    total = 0
    empty = 0
    with ThreadPoolExecutor(workers) as pool:
        for s, d in rows:
            trials = d["standard"]
            y = [v["clear"] for v in trials]
            if not 0 < sum(y) < N:
                continue
            groups = list(pool.map(trace, [(s, i, t) for i, t in enumerate(trials)]))
            if not all(groups):
                empty += 1
                continue
            logps = evaluate([v for group in groups for v in group], nets)
            total += len(logps)
            means = [
                x.mean(0)
                for x in np.split(logps, np.cumsum(list(map(len, groups)))[:-1])
            ]
            mixed.setdefault(s["opening"], []).append(gaps(y, means))
    if not mixed:
        raise ValueError("no mixed combat outcomes")
    # A later failure and the fourth battle can share the same opening.
    contrasts = {
        k: paired([np.mean([v[k] for v in items]) for items in mixed.values()])
        for k in next(iter(mixed.values()))[0]
    }
    return {
        "openings": len(mixed),
        "states": sum(map(len, mixed.values())),
        "empty": empty,
        "decisions": total,
        "contrasts": contrasts,
    }


def main(n):
    torch.set_num_threads(1)
    nets = {k: read_net(folder(ARMS[k])).eval() for k in ACTORS}
    out = {
        "source": digest(Path(__file__)),
        "actors": {k: stamp(k)["source"] for k in ACTORS},
    }
    for split in ("train", "hold"):
        rows = gather(split, ("standard",), 0)
        out[split] = {}
        for h in HEROES:
            item = assess(nets, [(r, d) for r, d in rows if r["hero"] == h], n)
            out[split][h] = item
            print(split, h, item, flush=True)
    Path("results/graph117-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
