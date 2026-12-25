"""Four policy/readout combinations on exactly the same blind-arm public menus."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, STREAM, encode, identity
from g26_model import Scratch, batch
from g27_cross import BLOCK, GRID, key, verify
from g27_graph import COEFS, crossed
from g27_rollout import OUT, collect

PANEL = BLOCK[:64] + BLOCK[500:564]


def sample(job):
    h, s = job
    _x, rows = collect(crossed("blind", False), h, s, STREAM, OUT / f"menu-{h}-{s}.bin")
    return [r for r in rows if "edge" in r]


@torch.no_grad()
def inspect(rows, models):
    changes = Counter()
    maxerr = 0.0
    for offset in range(0, len(rows), 48):
        x = rows[offset : offset + 48]
        b, e, z, m = batch(x)
        plus = e @ torch.tensor(COEFS["strong"])
        eligible = (plus > 0).any(dim=1)
        choices = {}
        changes["menus"] += len(x)
        changes["supported"] += int(eligible.sum())
        for arm, on in GRID:
            k = key(arm, on)
            logits = models[k](b, e).masked_fill(~m, -1e7)
            if k == "blind-off":
                maxerr = max(maxerr, float((logits - z).abs().max()))
            a = logits.argmax(1)
            choices[k] = a
            changes[k + "/top_supported"] += int((plus.gather(1, a[:, None]) > 0).sum())
            probs = logits.softmax(1)
            changes[k + "/prob_supported"] += float((probs * (plus > 0)).sum())
            changes[k + "/expected_support"] += float((probs * plus).sum())
        for k, v in choices.items():
            changes[k + "/changed_from_blind"] += int((v != choices["blind-off"]).sum())
        changes["strong_switch"] += int(
            (choices["strong-off"] != choices["strong-on"]).sum()
        )
        flips = choices["blind-off"] != choices["blind-on"]
        changes["kept_after_training"] += int(
            (flips & (choices["strong-off"] == choices["blind-on"])).sum()
        )
        changes["back_to_blind"] += int(
            (flips & (choices["strong-off"] == choices["blind-off"])).sum()
        )
    if maxerr > 5e-4:
        raise ValueError("changed replay")
    return dict(changes, maxerr=maxerr)


def main():
    torch.set_num_threads(1)
    models = {}
    locks = {}
    for arm, on in GRID:
        k = key(arm, on)
        locks[k] = verify(arm, on)
        net = Scratch()
        net.load_state_dict(
            torch.load(
                OUT / arm / "final/scratch.pt", map_location="cpu", weights_only=True
            )
        )
        with torch.no_grad():
            net.edges.copy_(torch.tensor(COEFS["strong" if on else "blind"]))
        exported = net.export(OUT / "validate" / k)
        runner = crossed(arm, on)
        expected = identity(runner)
        # Rust reads JSON coefficients as f32. Compare those exact values.
        actual = torch.tensor(
            json.loads((runner / "edges.json").read_text())["coefficients"],
            dtype=torch.float32,
        )
        if not torch.equal(net.edges, actual) or any(
            exported[t] != expected[t] for t in ("combat", "build")
        ):
            raise ValueError("changed exports")
        models[k] = net.eval()
    result = {"locks": locks, "per_role": len(PANEL)}
    for h in HEROES:
        with ThreadPoolExecutor(3) as pool:
            rows = [
                r for group in pool.map(sample, [(h, s) for s in PANEL]) for r in group
            ]
        result[h] = inspect(rows, models)
        print(h, result[h], flush=True)
    Path("results/graph27-menus.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
