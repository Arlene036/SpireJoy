"""Post-training diagnostic. No score or bootstrap here enters an optimizer."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from g21_collect import BASE, write
from g21_credit import geometry
from g21_fit import readstate
from g21_gaps import audit
from g22_fit import MODELS
from g22_run import OUT, relation


def separate(parent, trained, steps):
    """Repeated scaling of the entire head vs all retained optimizer increments."""
    factor = float(np.prod([row["projection"]["factor"] for row in steps[:-1]]))
    scaled = (factor - 1) * parent
    learned = trained - factor * parent
    np.testing.assert_allclose(scaled + learned, trained - parent, atol=1e-8)
    return factor, scaled, learned


def main():
    import torch

    torch.set_num_threads(1)
    z = dict(np.load(OUT / "fixed.npz"))
    counts = audit(
        z,
        {"guide": "off", "win": "winOff", "standard": "standardOff", "soft": "softOff"},
        relation("guide")["lambda"],
    )
    out = {"panel": counts, "head": {}, "contrasts": {}}

    def head(label):
        return readstate(label)["model"]["draft_out.weight"].numpy().astype(float)

    initial = head(BASE)
    parts = {}
    for k, label in MODELS.items():
        steps = json.loads(Path(f"results/graph22-{k}.json").read_text())["steps"]
        factor, scaled, learned = separate(initial, head(label), steps)
        out["head"][k] = {
            "retained_parent_factor": factor,
            "scaling_norm": float(np.linalg.norm(scaled)),
            "optimizer_norm": float(np.linalg.norm(learned)),
        }
        parts[k] = learned
    for a, b in combinations(MODELS, 2):
        earlier = z[a]
        later = z[b]
        i = earlier.argmax(1)
        j = later.argmax(1)
        mask = i != j
        rows = np.arange(len(i))
        gap = earlier[rows, i] - earlier[rows, j]
        delta = np.ptp(later - earlier, axis=1)
        out["contrasts"][a + "-" + b] = {
            "retained_optimizer_cosine": geometry(parts[a], parts[b])["cosine"],
            "changed": int(mask.sum()),
            "skip_boundary": int(((i == 3) ^ (j == 3)).sum()),
            "old_gap_median_on_changes": float(np.median(gap[mask]))
            if mask.any()
            else None,
            "within_menu_shift_p50_p90": np.quantile(delta, [0.5, 0.9]).tolist(),
            "changes": [j + 1 for j in np.flatnonzero(mask).tolist()],
        }
    write(Path("results/graph22-margin.json"), out)
    print(out["head"], out["contrasts"])
    print([counts[h]["guide"] for h in counts])


if __name__ == "__main__":
    main()
