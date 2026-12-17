"""Full joint PPO step, once per terminal objective. No validation data."""

import json
from pathlib import Path

from compass_fit import train
from delta_collect import ROOT
from delta_data import training
from pulse_reward import REFERENCE
from switch_collect import ALT
from switch_fit import restore
from tempo_data import SEED
from v9_collect import ACTOR, digest


def config():
    return {
        "seed": SEED,
        "parent": digest(ALT / "joint.pt"),
        "simulator": digest(ACTOR),
        "reference": digest(REFERENCE),
        "sources": {
            x: digest(Path(x + ".py"))
            for x in (
                "pulse_reward",
                "cascade_reward",
                "reprise_reward",
                "duet_reward",
                "delta_data",
                "delta_joint",
                "v9_train",
                "compass_fit",
                "tempo_data",
            )
        },
    }


def checkpoint(binary):
    return ROOT / ("win.pt" if binary else "quality.pt")


def load(binary, info):
    import torch

    saved = torch.load(checkpoint(binary), map_location="cpu", weights_only=True)
    if (
        saved["binary"] != binary
        or saved["config"] != config()
        or saved["info"] != json.loads(json.dumps(info))
        or len(saved["updates"]) != 3
        or any(
            x["ppo"]["draws"] != info["draws"] or not -1e-6 <= x["shift"]["kl"] <= 0.03
            for x in saved["updates"]
        )
    ):
        raise ValueError("checkpoint mismatch")
    return saved


def fit(binary, sample, info):
    import torch

    if checkpoint(binary).exists():
        load(binary, info)
        return
    torch.manual_seed(SEED)
    model, opt = restore()
    # The 'duet' route selects the third outcome channel and alpha = 0.8.
    updates = train(model, opt, sample, "win" if binary else "duet")
    p = checkpoint(binary)
    tmp = p.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "binary": binary,
            "info": json.loads(json.dumps(info)),
            "config": config(),
            "updates": updates,
        },
        tmp,
    )
    tmp.replace(p)
    load(binary, info)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True, parents=True)
    sample, *_, info = training()
    print("training", info, flush=True)
    for binary in (False, True):
        fit(binary, sample, info)
