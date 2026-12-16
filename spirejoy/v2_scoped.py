"""Scope sparse local preferences to similar visible build decisions, never combat."""

import json
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from v2_context import group
from v2_env import DEV, ROLES, ROOT, load
from v2_net import Adapter
from v2_signal import V, opt
from v2_taste import examples
from v2_train import generate, restore, sample, save


def context(x):
    # No action labels or offered card identities in this gate.
    mat, sec, kind, idx, _ = x
    mask = sec == 29
    # Fold card copies into the pooling weights. Include prior, rules, measured events
    # and usage data. Normalize per channel group to retain smaller components.
    weights = (mat[mask, -12] * 3).clamp_min(1).sqrt().unsqueeze(-1)

    def unit(v):
        return v / v.norm().clamp_min(1e-6)

    cards = mat[mask]
    relics = mat[sec == 8]
    deck = torch.cat(
        [
            unit(((cards[:, a:b]) * weights).sum(0))
            for a, b in ((0, 256), (256, 304), (304, 336), (336, 345))
        ]
    )
    return torch.cat(
        [
            unit(deck),
            unit(relics[:, :345].sum(0)),
            mat[0, -8:-5],
            (kind[idx] == 17).any().view(1),
        ]
    )


class Scoped(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.raw = Adapter()
        self.raw.open_draft = True
        self.personal = Adapter()
        self.personal.open_draft = True
        self.register_buffer("bank", bank)
        self.open_draft = True

    def gate(self, x):
        z = context(x)
        # Exact task, character and act match. Within those, compact-support
        # smoothing in visible history-free deck, relic and floor features.
        eligible = (self.bank[:, -4:-2] == z[-4:-2]).all(1) & (z[-1] == 1)
        deck = (1 - self.bank[:, :345] @ z[:345]).clamp_min(0)
        relic = (1 - self.bank[:, 345:690] @ z[345:690]).clamp_min(0)
        floor = (self.bank[:, -2] - z[-2]).abs()
        distance = 0.65 * deck + 0.15 * relic + 0.2 * floor
        return (eligible * (1 - distance / 0.25).clamp(0, 1)).max()

    def forward(self, x):
        logits, v, aux, ref = self.raw(x)
        weight = self.gate(x)
        if weight > 0:
            logits = torch.lerp(logits, self.personal(x)[0], weight)
        return logits, v, aux, ref


@torch.no_grad()
def compare(net):
    buckets = defaultdict(list)
    for role in ROLES:
        for f in sorted((ROOT / "dev_base").glob(role + "-*.gz")):
            d = load(f)
            for j, p in enumerate(d["path"]):
                if p["type"] != 10:
                    continue
                x = sample(d, j)
                w = net.gate(x).item()
                probs = torch.stack(
                    [m(x)[0].softmax(-1) for m in (net.raw, net.personal, net)]
                )
                a = probs.argmax(-1)
                buckets[f"{role}_act_{p['act']}"].append(
                    (w, float(a[1] != a[0]), float(a[2] != a[0]))
                )
                for i in range(len(p["kinds"])):
                    if role == "Silent" and V[opt(p, i)][1] == "NOXIOUS_FUMES_CARD":
                        supported, _keys = group(p, i)
                        buckets["offer_" + str(supported)].append(
                            tuple(probs[:, i].tolist())
                        )
    result = {}
    for k, vals in buckets.items():
        result[k] = {"n": len(vals), "means": np.mean(vals, 0).tolist()}
        if k.startswith("offer"):
            result[k]["reduced"] = sum(c < a - 1e-6 for a, b, c in vals)
    print(result, flush=True)
    (ROOT / "scoped_diagnostic.json").write_text(json.dumps(result, indent=2))
    for x, a, _ in examples():
        print(
            "training check", net.gate(x).item(), a, int(net(x)[0].argmax()), flush=True
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    anchors = torch.stack([context(x) for x, _, _ in examples()])
    net = Scoped(anchors)
    net.raw.load_state_dict(restore("open1").state_dict())
    net.personal.load_state_dict(restore("blend").state_dict())
    compare(net)
    save(net, "scoped")
    generate(net, "scoped", [(c, s) for s in DEV for c in ROLES], False, 2)


def restore_scoped():
    """Load local feature gates without requiring the user's annotation files."""
    from v2_train import digest

    model = torch.load(ROOT / "scoped.pt", weights_only=True)
    if model["features"] != digest(ROOT / "entities.npy") or model["actor"] != digest(
        ROOT.parent.parent / "net.e2ew"
    ):
        raise ValueError("Wrong features or model")
    m = Scoped(model["state"]["bank"])
    m.load_state_dict(model["state"])
    return m
