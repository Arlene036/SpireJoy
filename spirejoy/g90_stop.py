"""Check the gate against out-of-training, common-outcome stop advantages."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g73_probe import summarize
from g81_gate import predict
from g88_late import ROOT
from g88_restraint import contrast
from g89_stop import late, ordering, signs
from g90_audit import PANEL_FILE, actor, panel
from g90_play import stamp
from v8_collect import digest

ACTORS = ("base", "binary", "long", "prior", "full", "off", "boost")


def inspect(rows):
    gaps = np.vstack([signs(r) for r, _ in rows])
    n = np.array([r["n_classes"] for _, r in rows])
    out = {"n": len(rows), "actors": {}}
    stops = {}
    for k in ACTORS:
        probs = predict(actor(k), rows)
        entries = [
            contrast(p, r["take"], r["returns"])
            for p, (r, _) in zip(probs, rows, strict=True)
        ]
        stops[k] = np.asarray([e["skip"] for e in entries])
        out["actors"][k] = {
            "common": ordering(gaps, n, stops[k]),
            "own": summarize(entries),
        }
    for k in ("off", "boost"):
        if not np.allclose(stops[k], stops["full"], rtol=0, atol=2e-6):
            raise ValueError("skip shifted with KG")
    # Difference in expected one-step value of replacing only the gate.
    shift = stops["full"] - stops["prior"]
    gain = shift * gaps.mean(1)
    rng = np.random.default_rng(894)
    samples = rng.choice(gain, size=(5000, len(gain)), replace=True).mean(1)
    out["common_uniform_cards"] = {
        "delta": float(gain.mean()),
        "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
        "movement": float(abs(shift).mean()),
    }
    return out


def main():
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL_FILE),
        "late": digest(ROOT / "index.json"),
        "actors": {k: stamp(k) for k in ACTORS},
        "fresh": {h: inspect(panel(h)) for h in HEROES},
        "act2": {h: inspect(late(h)) for h in HEROES},
    }
    Path("results/graph90-stop.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
