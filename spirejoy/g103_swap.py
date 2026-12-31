"""Post-training 2 × 2 swap on identical offers. No replay or training changes."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g69_policy import policy
from g88_policy import PRIVATE as COMBAT
from g91_policy import SHARED
from g97_nav import probabilities
from g100_graph import trace
from g103_audit import actor
from g103_draft import CACHE
from g103_play import stamp
from g103_stop import differences
from v8_collect import digest

BUILD = ("build.", "norm.", "base.head_ooc.")
REFERENCE = Path("results/graph103-stop.json")


def effects(control, shared, build, full):
    return {
        "shared_only": shared - control,
        "build_only": build - control,
        "both": full - control,
        "interaction": full - build - shared + control,
    }


@torch.no_grad()
def evaluate(rows):
    left = actor("control")
    right = actor("full")
    a, b = left.state_dict(), right.state_dict()
    if a.keys() != b.keys():
        raise ValueError("different parameter names")
    for key in a:
        if key in {"edges", "base.prior"}:
            if not torch.equal(a[key], b[key]):
                raise ValueError("content drift")
        elif sum(key.startswith(g) for g in (BUILD, SHARED, COMBAT)) != 1:
            raise ValueError("unexpected parameter " + key)

    def run(net):
        ps = probabilities(lambda x, e: policy(net, x, e, "split")[0], rows)
        return np.array(
            [p[list(r["cls_kind"]).index(18)] for p, r in zip(ps, rows, strict=True)]
        )

    result = {"control": run(left), "full": run(right)}
    scratch = actor("control")
    for label, keys in (
        ("shared", SHARED),
        ("build", BUILD),
        ("combat", COMBAT),
        ("joint", (*SHARED, *BUILD)),
    ):
        scratch.load_state_dict(
            {k: b[k] if k.startswith(keys) else a[k] for k in a}, strict=True
        )
        result[label] = run(scratch)
    for x, y in [("control", "combat"), ("full", "joint")]:
        if not np.allclose(result[x], result[y], atol=1e-7, rtol=0):
            raise ValueError("combat weights affect drafts")
    return result


def main():
    reference = json.loads(REFERENCE.read_text())
    with np.load(CACHE, allow_pickle=False) as z:
        rows = [r for r in trace(2) if differences(r, z[str(r["opening"])]) is not None]
    result = evaluate(rows)
    out = {}
    for group, ref in reference["groups"].items():
        hero, act = group.split("/")
        assert hero in HEROES
        take = np.array(
            [r["hero"] == hero and (act == "0" or r["act"] == int(act)) for r in rows]
        )
        if take.sum() != ref["n"]:
            raise ValueError("unmatched sample")
        values = {k: result[k][take] for k in ("control", "shared", "build", "full")}
        for k in ("control", "full"):
            if abs(values[k].mean() - ref["same_order"][k][0]) > 1e-7:
                raise ValueError("baseline drift")
        out[group] = {
            "n": ref["n"],
            "means": {k: paired(v) for k, v in values.items()},
            "effects": {k: paired(v) for k, v in effects(**values).items()},
        }
    info = {
        "source": digest(Path(__file__)),
        "reference": digest(REFERENCE),
        "actors": {k: stamp(k) for k in ("full", "control")},
        "groups": out,
    }
    Path("results/graph103-swap.json").write_text(encode(info) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
