"""Where do the combat policies disagree with the search teacher? Held-out analysis only."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g65_panel import paired
from g76_train import read_net
from g106_bank import HOLD, manifest
from g106_play import ARMS, CELLS, folder, stamp
from g106_train import extract
from v8_collect import digest

FIELDS = (
    "kl",
    "within_play",
    "within_potion",
    "within_other",
    "between",
    "end_with_play",
    "potion_with_play",
    "teacher_end",
    "teacher_potion",
    "severe",
    "confident_error",
)


def breakdown(z, y, m, k):
    if (
        not torch.isfinite(z[m]).all()
        or not torch.isfinite(y[m]).all()
        or (m.sum(1) < 2).any()
    ):
        raise ValueError("invalid combat state")
    p = z.double().masked_fill(~m, -1e7).log_softmax(1)
    q = y.double().masked_fill(~m, -1e7).log_softmax(1)
    card = m & ((k == 1) | (k == 2))
    stop = m & (k == 3)
    item = m & ((k == 4) | (k == 5))
    other = m & ~(card | stop | item)
    if (stop.sum(1) > 1).any():
        raise ValueError("ambiguous end turn")
    total = (p.exp() * (p - q)).sum(1)
    across = torch.zeros_like(total)
    within = []
    for c in (card, item, other, stop):
        a = p.masked_fill(~c, -1e7).logsumexp(1)
        b = q.masked_fill(~c, -1e7).logsumexp(1)
        coarse = a.exp() * (a - b)
        across += coarse
        within.append((p.exp() * (p - q) * c).sum(1) - coarse)
    if (
        not torch.allclose(total, across + sum(within[:3]), atol=1e-8)
        or min(v.min() for v in within) < -1e-7
    ):
        raise ValueError("invalid KL decomposition")

    def mass(x, c):
        return (x.exp() * c).sum(1).masked_fill(~(c.any(1) & card.any(1)), torch.nan)

    # Sampling or preferring an option the teacher scored far below its favorite.
    low = (p.max(1, keepdim=True).values - p) >= 4
    error = low.gather(1, q.argmax(1, keepdim=True)).squeeze(1)
    return torch.stack(
        (
            total,
            *within[:3],
            across,
            mass(q, stop),
            mass(q, item),
            mass(p, stop),
            mass(p, item),
            (q.exp() * low).sum(1),
            error.double(),
        ),
        dim=1,
    )


def aggregate(groups):
    result = {}
    for t, key in enumerate(FIELDS):
        x = []
        n = 0
        for values in groups.values():
            a = np.asarray(values)[:, :, t]
            keep = np.isfinite(a).all(1)
            if keep.any():
                n += int(keep.sum())
                x.append(a[keep].mean(0))
        if x:
            data = np.array(x)
            result[key] = {
                "menus": n,
                "openings": len(x),
                "means": dict(zip(CELLS, data.mean(0).tolist(), strict=True)),
                "full-local": paired(data[:, 2] - data[:, 1]),
            }
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    entries = manifest(True)
    nets = [read_net(folder(ARMS[k])) for k in CELLS]
    out = {
        "source": digest(Path(__file__)),
        "archive": digest(HOLD),
        "actors": {k: stamp(k) for k in CELLS},
    }
    for h in HEROES:
        groups = defaultdict(list)
        for d in entries:
            if d["hero"] != h:
                continue
            seq = [r[0] for r in extract(d)]
            for i in range(0, len(seq), 96):
                b, e, z, m = batch(seq[i : i + 96])
                if e.any() or not b.is_combat.all():
                    raise ValueError("assistance")
                mat = torch.stack(
                    [breakdown(z, net(b, e), m, b.cls_kind) for net in nets], 1
                )
                groups[d["opening"]].extend(mat.numpy())
        out[h] = aggregate(groups)
        print(h, out[h]["kl"], flush=True)
    Path("results/graph106-errors.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
