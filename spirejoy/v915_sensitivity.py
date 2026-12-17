"""Check the local effect of matching spread on every replayed reward decision."""

import json

import numpy as np
import torch

from v9_collect import ROLES, read
from v9_data import decode
from v913_collect import OUT as ROLLS
from v913_collect import PANELS
from v913_sampling import tail_logits
from v915_run import OUT
from v915_spread import centered, local_slope


def slopes(logits, chosen):
    valid = torch.isfinite(logits)
    ix = torch.arange(len(chosen))
    probs = tail_logits(logits).softmax(-1)
    rare = logits.softmax(-1)[ix, chosen] < 0.001
    _, den = centered(logits, valid)
    live = local_slope(logits, probs)[ix, chosen]
    fixed = (1 - probs[ix, chosen]) / 4
    if not valid[ix, chosen].all() or not torch.isfinite(live).all():
        raise ValueError("invalid on-policy slope")
    eligible = (valid.sum(1) > 1) & (fixed > 0)
    return [
        (bool(rare[i]), float(live[i] / fixed[i]), float(1 / den[i, 0]))
        for i in eligible.nonzero().flatten()
    ]


def summarize(rows):
    if not rows:
        return {"menus": 0}
    _, own, radial = np.array(rows).T
    return {
        "menus": len(rows),
        "negative": int((own < 0).sum()),
        "own_median": float(np.median(own)),
        "own_below_half": int((own < 0.5).sum()),
        "scale_sensitivity_median": float(np.median(radial)),
    }


@torch.no_grad()
def run():
    rows = []
    total = 0
    for label, _, block in PANELS:
        root = ROLLS / label
        meta = json.loads((root / "collected.json").read_text())["coverage"]
        for role in ROLES:
            entries = []
            for s in block:
                path = root / "train" / f"{role}-{s}.gz"
                end = read(path)[0]["end"]
                entries.extend(
                    (torch.tensor(x["logits"], dtype=torch.double), x["a"])
                    for x in decode(path.with_suffix(".bin"))
                    if x["index"] >= end and x["dtype"] == 10
                )
            padded = torch.nn.utils.rnn.pad_sequence(
                [r[0] for r in entries], batch_first=True, padding_value=-torch.inf
            )
            batch = slopes(padded, torch.tensor([r[1] for r in entries]))
            if (
                len(entries) != meta[role]["decisions"]
                or sum(x[0] for x in batch) != meta[role]["rare_actions"]
            ):
                raise ValueError("changed reward data")
            total += len(entries)
            rows.extend(batch)
    return {
        "total_rows": total,
        "eligible": summarize(rows),
        "rare": summarize([x for x in rows if x[0]]),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    result = run()
    print(result)
    (OUT / "sensitivity.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
