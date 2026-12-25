"""Verify the two random roots and the recorded self-play handoffs locally."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import encode, identity
from g26_model import SEED, Scratch
from g27_graph import COEFS
from g32_rollout import ARMS


def read(root, file):
    return json.loads((root / file).read_text())


def tower_pair(stamp):
    return stamp["combat"], stamp["build"]


def link(path, source, field, end, steps, *, new_graph=False):
    root = Path("runs/g" + path)
    log = "updates.jsonl" if path == "26/two" else "history.jsonl"
    entries = list(map(json.loads, (root / log).read_text().splitlines()))
    meta = read(root, "protocol.json")
    first = entries[0]["start"]
    if (
        meta[field] != source
        or tower_pair(first) != tower_pair(source)
        or (not new_graph and first != source)
        or [t["step"] for t in entries[:steps]] != list(range(1, steps + 1))
    ):
        raise ValueError(f"broken handoff at {path}")
    if new_graph and first != meta.get("training", meta["start"]):
        raise ValueError("graph override changed")
    actual = identity(root / end)
    expected = (
        entries[steps]["start"] if steps < len(entries) else read(root, "complete.json")
    )
    if actual != expected:
        raise ValueError(f"wrong export at {path}")
    return {"run": path, "input": first, "batches": steps, "output": actual}


def verify():
    torch.set_num_threads(1)
    result = {}
    with TemporaryDirectory() as tmp:
        net = Scratch(seed=SEED)
        for name, folder, scale in (
            ("root", "26/two/init", 0),
            ("strict_root", "31/fresh/step0", 1),
        ):
            net.edges.requires_grad_(False)
            net.edges.copy_(scale * torch.tensor(COEFS["strong"]))
            stamp = net.export(Path(tmp) / name)
            root = Path("runs/g" + folder)
            state = torch.load(
                root / "scratch.pt", map_location="cpu", weights_only=True
            )
            if (
                stamp != identity(root)
                or state.keys() != net.state_dict().keys()
                or not all(
                    torch.equal(t, state[k]) for k, t in net.state_dict().items()
                )
            ):
                raise ValueError("initial state differs from fresh construction")
            result[name] = stamp
    result["strict"] = [
        link("31/fresh", result["strict_root"], "initial", f"step{i}", i)
        for i in (32, 64)
    ]
    previous = result["root"]
    chain = []
    for path, field, end, steps in (
        ("26/two", "init", "pre", 16),
        ("27/strong", "start", "final", 48),
        ("28/practice", "initial", "step64", 64),
        ("29/delayed", "initial", "step80", 80),
        ("30/settled", "initial", "step64", 64),
        ("31/joint", "parent", "step64", 64),
    ):
        row = link(path, previous, field, end, steps, new_graph=path == "27/strong")
        chain.append(row)
        previous = row["output"]
    result["chain"] = chain
    result["arms"] = {
        k: link(f"32/{k}", previous, "parent", "step64", 64, new_graph=k == "strong")
        for k in ARMS
    }
    return result


if __name__ == "__main__":
    Path("results/graph32-origin.json").write_text(encode(verify()) + "\n")
