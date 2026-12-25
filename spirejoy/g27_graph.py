"""Graph-only intervention on the Scratch 27 curriculum with a crossed inference test."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

from g26_eval import HEROES, identity
from g27_rollout import OUT, PRE, collect
from joyrm.scratch27 import stage
from v8_collect import digest

COEFS = {
    "blind": [0.0] * 10,
    "strong": [1.2, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
}


def crossed(arm, on):
    return OUT / (arm + ("-on" if on else "-off"))


def fingerprint():
    from g27_train import hashes

    return {
        **hashes(),
        **{s: digest(Path(s)) for s in ("g27_graph.py", "GRAPH27_GRAPH.md")},
    }


def train(arm):
    import torch

    from g27_train import BASE, STEPS, checkpoint, load_start, update

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=False)
    policy = folder / "current"
    net = load_start()
    if net.export(policy) != identity(PRE):
        raise ValueError("wrong pretraining")
    net.edges.requires_grad_(False)
    net.edges.copy_(torch.tensor(COEFS[arm]))
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.001, eps=1e-6
    )
    meta = {
        "start": identity(PRE),
        "source": fingerprint(),
        "training": net.export(policy),
    }
    (folder / "protocol.json").write_text(json.dumps(meta))
    with ThreadPoolExecutor(4) as pool, (folder / "history.jsonl").open("x") as log:
        for i in range(STEPS):
            start = net.export(policy)
            phase = stage("curriculum", i)
            work = [
                (
                    policy,
                    h,
                    BASE + i * 8 + n,
                    s,
                    folder / f"{n}-{h}-{s}.bin",
                    s == 1 and n % 2 == 0,
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda j: collect(*j), work))
            rec = update(net, opt, episodes, phase)
            if not torch.equal(net.edges, torch.tensor(COEFS[arm])):
                raise ValueError("readout moved")
            item = dict(
                step=i + 1,
                start=start,
                phase=phase,
                **{
                    k: sum(x[k] for x, _ in episodes)
                    for k in ("cleared", "acts", "won", "cap", "floor")
                },
                **rec,
            )
            print(json.dumps(item, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                phase,
                item["floor"] / 32,
                item["acts"],
                item["won"],
                item["sweeps"],
                item["options"],
                flush=True,
            )
    original = checkpoint(net, folder / "final")
    for on in (True, False):
        dest = crossed(arm, on)
        dest.mkdir()
        for f in ("build.e2ew", "combat.e2ew", "off.json"):
            copyfile(folder / "final" / f, dest / f)
        (dest / "edges.json").write_text(
            json.dumps({"coefficients": COEFS["strong" if on else "blind"]})
        )
    (folder / "complete.json").write_text(json.dumps(original))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=COEFS)
    train(p.parse_args().arm)
