"""Remove the pair loss only. Replay the independent build update before ablation."""

import json
import shutil
from pathlib import Path

import span_fit
from loom_data import prepare
from loom_fit import LIMIT, RATE, STEPS, objective
from soft_fit import actor_files
from span_data import ROOT as SOURCE
from switch_fit import restore
from v9_collect import digest

ROOT = Path("runs/axis")
PARENT = {"binary": "binary", "axis": "span"}
LABELS = tuple(PARENT)


def config():
    c = span_fit.config()
    c["sources"]["axis_fit"] = digest(Path(__file__))
    c["pair_coefficient"] = 0.0
    return c


def validate(label):
    ref = span_fit.validate(PARENT[label])
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    if (
        d["label"] != label
        or d["config"] != config()
        or d["reference"] != ref["checkpoint"]
        or d["training"] != ref["training"]
        or d["actors"] != list(map(digest, actor_files(folder)))
        or d["actors"][1] != ref["actors"][1]
        or d["checkpoint"] != digest(folder / "joint.pt")
        or d["ranked_max_error"] > 1e-5
        or d["build_delta"] <= 0
        or len(d["path"]) != STEPS + 1
        or d["final"] != d["path"][-1]
        or not all(
            p["ranking"] == 0
            and p["combat"] == prior["combat"]
            and all(-1e-6 <= p[k][1] <= limit for k, limit in LIMIT.items())
            for p, prior in zip(d["path"], ref["path"], strict=True)
        )
    ):
        raise ValueError("invalid matched ablation")
    return d


def disable_ranking(stream):
    return [{k: v for k, v in b.items() if k != "pair"} for b in stream]


def update(stream, col, ref):
    import torch

    from loom_net import groups

    m = restore()[0].eval()
    params = groups(m)
    combat = {id(p) for p in params["combat"]}
    if any(id(p) in combat for k in ("build", "draft") for p in params[k]):
        raise ValueError("cannot separate gradient")
    for p in params["combat"]:
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(
        [{"params": ps, "lr": RATE[k]} for k, ps in params.items() if k != "combat"]
    )
    history = []
    for i in range(STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        result = objective(m, stream, col, i < STEPS)
        if result["combat"] != [0.0, 0.0]:
            raise ValueError("unexpected combat rows")
        result["combat"] = ref["path"][i]["combat"]
        if any(not -1e-6 <= result[k][1] <= limit for k, limit in LIMIT.items()):
            raise ValueError("KL limit")
        history.append(result)
        print(col, i, result, flush=True)
        if i < STEPS:
            optimizer.step()
    return m, history


def restore_combat(model, original):
    """Restore exactly the disjoint combat parameters. Include all frozen tensors in the check."""
    import torch

    from loom_net import groups

    targets = {id(p) for p in groups(model)["combat"]}
    state = model.state_dict()
    if state.keys() != original.keys():
        raise ValueError("checkpoint layout")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if id(p) in targets:
                p.copy_(original[name])
    return max(
        (p.double() - original[name].double()).abs().max().item()
        for name, p in state.items()
    )


def train():
    import torch

    from loom_batches import check, pack

    torch.set_num_threads(3)
    rows, info = prepare()
    stream = pack([r for r in rows if r["route"] != 2])
    del rows
    errors = check(restore()[0].eval(), stream)
    plain = disable_ranking(stream)
    print("verified", info, errors, flush=True)
    for label in reversed(LABELS):
        ref = span_fit.validate(PARENT[label])
        if any(ref["training"][k] != v for k, v in info.items()) or not all(
            b["route"] in (0, 1) for b in stream
        ):
            raise ValueError("unmatched training inputs")
        folder = ROOT / label
        if (folder / "summary.json").exists():
            validate(label)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        source = SOURCE / PARENT[label]
        original = torch.load(
            source / "joint.pt", map_location="cpu", weights_only=True
        )["model"]
        col = span_fit.LABELS.index(PARENT[label])
        replay, _ = update(stream, col, ref)
        error = restore_combat(replay, original)
        print("ranked replay", label, error, flush=True)
        if not 0 <= error <= 1e-5:
            raise ValueError("cannot reproduce reference")
        del replay
        m, history = update(plain, col, ref)
        delta = restore_combat(m, original)
        diagnostic = objective(m, stream, col, False)["ranking"]
        b, c, d = actor_files(folder)
        m.export(b, False, label)
        shutil.copyfile(actor_files(source)[1], c)
        m.export(d, False, label, draft=True)
        torch.save({"model": m.state_dict()}, folder / "joint.pt")
        result = {
            "label": label,
            "config": config(),
            "training": ref["training"],
            "reference": ref["checkpoint"],
            "params": ref["params"],
            "ranked_max_error": error,
            "build_delta": delta,
            "path": history,
            "final": history[-1],
            "combat_source": "copied matched independent update and metrics",
            "inactive_pair_loss": diagnostic,
            "actors": list(map(digest, (b, c, d))),
            "checkpoint": digest(folder / "joint.pt"),
        }
        tmp = folder / "summary.tmp"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(folder / "summary.json")
        validate(label)
        print("saved", label, flush=True)


if __name__ == "__main__":
    train()
