"""Distinguish simultaneous optimization from learning across refreshed rollouts."""

from collections import Counter
from pathlib import Path

from g17_run import ACTORS, ROOT, validated, write


def group(name):
    if name.startswith(("base.blocks.3.", "base.norm.", "base.head_combat.")):
        return "combat"
    if name.startswith(("build_last.", "build_norm.", "base.head_ooc.", "draft_out.")):
        return "build"
    if name in ("edge", "adapter", "gate", "mixer"):
        return "graph"
    return "other"


def compare(a, b):
    import torch

    lhs, rhs = validated(a), validated(b)

    def tensors(k):
        state = torch.load(
            ROOT / ACTORS[k] / "joint.pt", map_location="cpu", weights_only=True
        )
        return {**state.pop("model"), **state}

    x, y = tensors(a), tensors(b)
    if set(x) != set(y):
        raise ValueError("different architecture")
    count, changed = Counter(), Counter()
    for k in x:
        g = group(k)
        count[g] += 1
        changed[g] += int(not torch.equal(x[k], y[k]))
    return {"all": count, "changed": changed, "same_graph_config": lhs == rhs}


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    data = {
        a + "-" + b: compare(a, b)
        for a, b in (
            ("guide", "combat"),
            ("combat", "standard"),
            ("first", "guide"),
            ("guide", "win"),
        )
    }
    print(data)
    write(Path("results/graph17-towers.json"), data)
