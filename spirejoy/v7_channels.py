"""Post hoc input sensitivity on a fixed set of control menus. No policy updates."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from v2_net import entities
from v2_signal import V
from v2_train import digest
from v4_audit import options
from v4_data import TEST, D
from v4_train import AGENT, fingerprint, sample
from v5_audit import WATCH
from v5_eval import control
from v6_train import restore

BLOCKS = {
    "all": None,
    "without_rule_vector": slice(304, 336),
    "without_probes": slice(336, 345),
    "without_ID": slice(0, 256),
    "without_mechanisms": slice(568, 656),
}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    ref = json.loads((D / "training.json").read_text())["fingerprint"]
    model = restore()
    sim = digest(AGENT)
    out = {"policy": fingerprint(model), "agent": sim, "per_role": len(TEST)}
    norms = {
        V[i][1]: float(np.linalg.norm(entities()[i, 0, 304:336]))
        for i in V
        if V[i][0] == "card"
    }
    values = [r for r in norms.values() if r > 0]
    out["nonzero_base_cards"] = {
        "n": len(values),
        "median": float(np.median(values)),
        "max": max(values),
        "watch": {k: norms[k] for names in WATCH.values() for k in names},
    }
    for c in WATCH:
        counts = defaultdict(Counter)
        for s in TEST:
            d, _ = control(c, s, ref, sim)
            for j, p in enumerate(d["path"]):
                if p["type"] != 10:
                    continue
                labels = options(p)
                names = set(labels) & set(WATCH[c])
                if not names:
                    continue
                item = sample(d, j)
                for name in names:
                    counts[name]["offers"] += 1
                for block, sl in BLOCKS.items():
                    x = item[0].clone()
                    if sl is not None:
                        x[:, sl] = 0
                    a = int(model((x, *item[1:]))[0].argmax())
                    for name in names:
                        counts[name][block] += int(labels[a] == name)
        out[c] = dict(sorted(counts.items()))
        print(c, out[c], flush=True)
    path = Path("runs/v7/channels.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
