"""Direct vs learned graph effects and skip odds before and after each stage."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_audit import infer
from g57_validate import check
from g60_rows import policy
from g62_panel import rows
from g65_panel import paired
from g65_policy import birth
from g65_transfer import evidence
from g65_validate import sample
from g66_graph import test_menu as permutation
from g68_play import ARMS, BASE, folder, settings, stamp
from v8_collect import digest

CHECK = range(176900000, 176900006)


def locations():
    return {
        "start": Path("runs/g66/full/step0"),
        "base": folder(ARMS["base"]),
        "prebare": BASE / "bare/step64",
        **{k: folder(a) for k, a in ARMS.items() if k == a.arm},
    }


def load(p):
    model = policy()
    model.load_state_dict(torch.load(p / "scratch.pt", weights_only=True))
    return model.eval()


def verify(k, net):
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in CHECK:
            for tag, row in sample(k, h, s, run=settings):
                groups[tag].append(row)
    return {
        "stamp": stamp(k),
        "model": digest(folder(ARMS[k]) / "scratch.pt"),
        "groups": {tag: check(net, rs) for tag, rs in groups.items()},
    }


def stats(data, models):
    items = [x for x in data if np.count_nonzero(x["cls_kind"] == 18) == 1]
    signal = [
        np.asarray(r["edge"]) @ models["full"].edges.detach().numpy() for r in items
    ]
    values = {}
    raw = {}
    for k, net in models.items():
        logits = infer(net, items, "off")
        raw[k] = logits
        for gain in [1, 4] if k == "full" else [1]:
            v = [
                evidence(r, z.astype(float), b * gain, 1, "bare" not in k)
                for r, z, b in zip(items, logits, signal, strict=True)
            ]
            key = k if gain == 1 else "boost"
            values[key] = {
                m: np.array([o[m] for o in v if m in o])
                for m in sorted(set().union(*v))
            }
    pairs = [
        ("full", "wide"),
        ("base", "prebare"),
        ("full", "base"),
        ("full", "bare"),
        ("full", "win"),
        ("base", "start"),
        ("boost", "full"),
    ]
    out = {
        "excluded": len(data) - len(items),
        "counts": {m: len(v) for m, v in values["full"].items()},
        "means": {
            k: {m: float(v.mean()) for m, v in a.items()} for k, a in values.items()
        },
        "diff": {
            a + "-" + b: {m: paired(v - values[b][m]) for m, v in values[a].items()}
            for a, b in pairs
        },
    }
    out["placebo"] = {}
    for phase, active, baseline in (
        ("pre", "base", "prebare"),
        ("tuned", "full", "bare"),
    ):
        for scale in (1, 4):
            sample = []
            for i, (item, b) in enumerate(zip(items, signal, strict=True)):
                # Only the action probabilities are current. These future outcomes
                # belong to the archived policy common to the compared menus.
                comp = permutation(
                    {
                        "full": raw[active][i].astype(float),
                        "bare": raw[baseline][i].astype(float),
                    },
                    b,
                    {"reference": item["returns"]},
                    item["cls_kind"] == 17,
                    scale,
                )
                if comp is not None:
                    sample.append(comp)
            out["placebo"][f"{phase}-{scale}"] = {
                "n": len(sample),
                "stats": {
                    k.replace("_act1_", "_first_battle_"): paired(
                        [r[k] for r in sample]
                    )
                    for k in (sample[0] if sample else {})
                },
            }
    return out


def main():
    torch.set_num_threads(1)
    verified = {}
    for k, cfg in ARMS.items():
        net = load(folder(cfg))
        net.edges.mul_(cfg.graph)
        result = verify(k, net)
        verified[k] = result
        print(
            k, max(x["log_prob_error"] for x in result["groups"].values()), flush=True
        )
    Path("results/graph68-validate.json").write_text(encode(verified) + "\n")
    nets = {k: load(p) for k, p in locations().items()}
    for k in ("full", "bare", "win"):
        net = load(Path("runs/g66") / k / "step0")
        init = birth(k)
        if any(
            not torch.equal(t, init.state_dict()[name])
            for name, t in net.state_dict().items()
        ):
            raise ValueError("different initialization")
    data = list(rows("hold"))
    out = {
        "panel": digest(Path("runs/g62/hold/complete.json")),
        "code": digest(Path(__file__)),
        "weights": {k: digest(p / "scratch.pt") for k, p in locations().items()},
    }
    for hero in HEROES:
        out[hero] = {
            kind: stats(
                [r for r in data if r["hero"] == hero and r["kind"] == kind], nets
            )
            for kind in ("draft", "late")
        }
    Path("results/graph68-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
