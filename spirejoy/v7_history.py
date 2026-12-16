"""Recover exact draft snapshots, then measure rank reversals on identical public states."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from v2_env import ROLES, load
from v2_train import digest
from v4_audit import options
from v4_data import TEST, TRAIN, D
from v4_train import AGENT, BATCH, fingerprint, guard, inputs, ppo, sample, warm
from v5_audit import WATCH
from v5_eval import control
from v6_train import OUTPUT, build

CACHE = OUTPUT / "replay"


def recover():
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    torch.manual_seed(4013)
    random.seed(4014)
    meta = json.loads((OUTPUT / "training.json").read_text())
    if meta["agent"] != digest(AGENT) or meta["inputs"] != inputs():
        raise ValueError("Simulator mismatch")
    model = build("standard")
    model.draft_prior.fill_(True)
    if meta["warm"] != warm(model, meta["inputs"]):
        raise ValueError("Unexpected warmup data")
    model.draft_prior.fill_(False)
    from v6_model import reward_menu

    CACHE.mkdir(exist_ok=True)
    for i, b in enumerate(meta["ppo"]):
        stamp = fingerprint(model)
        if stamp != b["producer"]:
            raise ValueError("Checkpoint mismatch")
        torch.save(model.state_dict(), CACHE / f"{stamp}.pt")
        ds = []
        for s in TRAIN[i * BATCH : (i + 1) * BATCH]:
            for c in ROLES:
                d = load(D / "train" / stamp / f"{c}-{s}.gz")
                if (d["role"], d["seed"], d["producer"], d["agent"]) != (
                    c,
                    s,
                    stamp,
                    meta["agent"],
                ):
                    raise ValueError("Wrong replay")
                ds.append(d)
        model.eval()
        ppo(model, ds, no_kl=reward_menu)
    if fingerprint(model) != meta["fingerprint"]:
        raise ValueError("Final policy mismatch")
    torch.save(model.state_dict(), CACHE / f"{fingerprint(model)}.pt")


@torch.inference_mode()
def diagnose():
    torch.set_num_threads(1)
    meta = json.loads((OUTPUT / "training.json").read_text())
    ref = json.loads((D / "training.json").read_text())["fingerprint"]
    stamps = [b["producer"] for b in meta["ppo"]] + [meta["fingerprint"]]
    models = []
    for k in stamps:
        m = build("standard")
        m.load_state_dict(torch.load(CACHE / f"{k}.pt", weights_only=True))
        if fingerprint(m) != k:
            raise ValueError("Unverified snapshot")
        models.append(m.eval())
    out = {"models": stamps, "per_role": len(TEST), "agent": digest(AGENT)}
    for c in ROLES:
        counts = defaultdict(list)
        for s in TEST:
            d, _ = control(c, s, ref, out["agent"])
            for j, p in enumerate(d["path"]):
                if p["type"] != 10:
                    continue
                labels = options(p)
                names = set(labels) & set(WATCH[c])
                if not names:
                    continue
                x = sample(d, j)
                scores = torch.stack([m(x)[0] for m in models])
                acts = scores.argmax(dim=-1).tolist()
                prob = scores.softmax(-1)
                for name in names:
                    mask = torch.tensor([k == name for k in labels])
                    counts[name].append(
                        np.stack(
                            [
                                [int(labels[a] == name) for a in acts],
                                prob[:, mask].sum(dim=1).numpy(),
                            ]
                        )
                    )
        out[c] = {}
        for name in sorted(counts):
            a = np.stack(counts[name])
            out[c][name] = {
                "offers": len(a),
                "picks": a[:, 0, :].sum(axis=0).astype(int).tolist(),
                "mean_softmax": a[:, 1, :].mean(axis=0).tolist(),
            }
        print(c, out[c], flush=True)
    dest = Path("runs/v7/history.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover", action="store_true")
    if parser.parse_args().recover:
        recover()
    else:
        diagnose()
