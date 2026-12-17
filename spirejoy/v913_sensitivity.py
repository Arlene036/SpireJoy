"""Inspect the policy slope at collection time without using card identities."""

import json
from collections import defaultdict

import numpy as np
import torch

from v9_collect import ROLES, read
from v9_data import decode
from v913_collect import OUT, PANELS
from v913_sampling import local_derivative, tail_logits


def slope_ratios(logits, chosen):
    """Ratio of local derivatives of log action probability at equal probabilities."""
    ix = torch.arange(len(chosen))
    p = tail_logits(logits).softmax(-1)
    cold = logits.softmax(-1)[ix, chosen]
    keep = cold < 0.001
    slope = local_derivative(logits)[ix, chosen][keep]
    fixed = (1 - p[ix, chosen][keep]) / 4
    if not (fixed > 0).all() or not (slope > 0).all():
        raise ValueError("invalid slope")
    return (slope / fixed).tolist()


def summarize(rows):
    if not rows:
        return {"rows": 0}
    a = np.array(rows)
    return {
        "rows": len(rows),
        "attenuated": int((a < 1 - 1e-9).sum()),
        "below_half": int((a < 0.5).sum()),
        "median_ratio": float(np.median(a)),
    }


@torch.no_grad()
def run():
    rows = defaultdict(list)
    for label, _, block in PANELS:
        folder = OUT / label
        counts = json.loads((folder / "collected.json").read_text())["coverage"]
        for role in ROLES:
            entries = []
            for seed in block:
                path = folder / "train" / f"{role}-{seed}.gz"
                end = read(path)[0]["end"]
                entries.extend(
                    (torch.tensor(r["logits"], dtype=torch.double), r["a"])
                    for r in decode(path.with_suffix(".bin"))
                    if r["dtype"] == 10 and r["index"] >= end
                )
            z = torch.nn.utils.rnn.pad_sequence(
                [r[0] for r in entries], batch_first=True, padding_value=-torch.inf
            )
            ratios = slope_ratios(z, torch.tensor([r[1] for r in entries]))
            if (
                len(entries) != counts[role]["decisions"]
                or len(ratios) != counts[role]["rare_actions"]
            ):
                raise ValueError("action count mismatch")
            rows[role].extend(ratios)
    result = {r: summarize(rows[r]) for r in ROLES}
    result["total"] = summarize([x for role in ROLES for x in rows[role]])
    print(result)
    (OUT / "sensitivity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
