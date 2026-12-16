"""Restore a bounded influence of the frozen scores by matching training-set scales."""

import json
import sys
from statistics import median

import torch

from v2_env import ROLES, load
from v4_data import FORK, D
from v4_train import branches, fingerprint, guard, inputs, sample
from v5_model import TransformerPolicy
from v6_model import reward_menu, with_prior
from v6_train import OUTPUT, restore

CONFIG = OUTPUT / "scales.json"


class BalancedPolicy(TransformerPolicy):
    def __init__(self, model, scale):
        super().__init__()
        self.load_state_dict(
            {k: v for k, v in model.state_dict().items() if k != "draft_prior"}
        )
        self.register_buffer("reward_scale", torch.tensor(float(scale)))

    def forward(self, item):
        if not reward_menu(item):
            return super().forward(item)
        logits = item[-1]
        delta, value, usage, _, events = super().forward(
            (*item[:-1], torch.zeros_like(logits))
        )
        prior = (logits - logits.max()).div(2.5).asinh() * 1.45 * 0.55
        scaled = self.reward_scale * prior
        return delta + scaled, value, usage, scaled, events


def spread(records):
    # Each original reward screen contributes once, no sibling duplication.
    if not records:
        raise ValueError("No reward screens")
    learned, frozen = zip(*records, strict=True)
    a, b = median(learned), median(frozen)
    if not 0 < a < b:
        raise ValueError("Expected a larger, finite frozen score scale")
    return {
        "menus": len(records),
        "learned_median": a,
        "frozen_median": b,
        "ratio": a / b,
    }


@torch.inference_mode()
def calibrate():
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    source = inputs()
    model = restore()
    probe = with_prior(model, True)
    rows = {c: [] for c in ROLES}
    for c in ROLES:
        for s in FORK:
            d = load(D / "fork" / f"{c}-{s}.gz")
            branches(d, c, s, source["actor"])
            for j, p in enumerate(d["path"]):
                if 17 not in p["kinds"] or len(p["kinds"]) < 2:
                    continue
                item = sample(d, j)
                own = model(item)[0]
                prior = probe(item)[3]
                rows[c].append(
                    ((own.max() - own.min()).item(), (prior.max() - prior.min()).item())
                )
    pooled = spread([r for group in rows.values() for r in group])
    m = BalancedPolicy(model, pooled["ratio"])
    result = {
        "source": fingerprint(model),
        "policy": fingerprint(m),
        "pooled": pooled,
        **{c: spread(v) for c, v in rows.items()},
    }
    CONFIG.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def balanced():
    meta = json.loads(CONFIG.read_text())
    src = restore()
    model = BalancedPolicy(src, meta["pooled"]["ratio"])
    if fingerprint(src) != meta["source"] or fingerprint(model) != meta["policy"]:
        raise ValueError("Score calibration mismatch")
    return model.eval()


if __name__ == "__main__":
    calibrate()
