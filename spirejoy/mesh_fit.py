"""Train a candidate on the same fixed starts, options and trajectories as Win only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import canopy_fit as base
import cohort_fit as reference
import mesh_rewards as rm
import tandem_data
from chord_fit import valid_step
from chord_loss import adjust, fork_loss, preferences
from junction_data import write
from loom_fit import RATE, STEPS, objective
from relay_cache import model_for
from rise_fit import relabel
from soft_fit import actor_files
from span_data import Stream
from tandem_fit import options
from v9_collect import digest

OUT = rm.ROOT / "mesh"


def config():
    return {
        "source": digest(Path(__file__)),
        "model": digest(rm.PACKAGE),
        "payments": digest(rm.TABLE),
        "reference": reference.config(),
    }


def comparisons(table):
    """One scalar label per simulated run. Group the four options by chance stream."""
    for row, original in base.groups(base.data.load()):
        key = row["key"]
        split = "expanded" if key in table["expanded"] else "original"
        w = original[:, :, 0]
        y = np.asarray(table[split][key]).reshape(w.shape)
        if w.shape[1] != 4 or not np.array_equal(y > 0, w):
            raise ValueError("winner mismatch")
        yield (
            row,
            np.stack((w, y), -1),
            base.data.CACHE if split == "expanded" else None,
        )
    for row in tandem_data.load():
        yield row, options(row, table), tandem_data.CACHE


def prepare(folder):
    import torch

    from loom_batches import check, collate

    truth = reference.validate("binary")
    table = rm.load()
    rows = Stream([])
    parts, x, keep, info = base.natural()
    relabel(parts, x, table["natural"], branched=False)
    info["selected"] = base.append(folder, rows, parts, x, keep)
    print("natural", info["selected"], flush=True)
    del parts, x, keep
    menus, targets, groups = [], [], []
    for row, y, cache in comparisons(table):
        menus.append(base.menu(row))
        targets.append([preferences(y[:, :, k]) for k in range(2)])
        if cache is not None:
            groups.append((row, y, cache))
    if len(menus) != 160 or len({(r["key"], r["idx"]) for r, _, _ in groups}) != 88:
        raise ValueError("unexpected fork population")
    info["after_intervention"], signal = reference.suffix_batch(folder, rows, groups)
    print("matched groups", signal, flush=True)
    actor = model_for("binary")
    batch = collate(menus, None)
    info["errors"] = check(actor, rows)
    if info != truth["training"] or check(actor, [batch]) != truth["menu_errors"]:
        raise ValueError("mismatched training data")
    return (
        actor,
        rows,
        (batch, torch.tensor(np.asarray(targets), dtype=torch.float32)),
        signal,
    )


def update(actor, rows, pair):
    import torch

    from loom_net import groups

    params = groups(actor)
    initial = {k: [w.detach().clone() for w in v] for k, v in params.items()}
    opt = torch.optim.Adam([{"params": v, "lr": RATE[k]} for k, v in params.items()])
    history = []
    for step in range(STEPS + 2):
        train = step < STEPS
        if step == STEPS + 1:
            solution = adjust(actor, rows, pair, 1)
        opt.zero_grad(set_to_none=True)
        record = objective(actor, rows, 1, train)
        record["comparison"] = fork_loss(actor, pair, 1, train)
        if not valid_step(record):
            raise ValueError("out of trust region")
        history.append(record)
        print(step, record, flush=True)
        if train:
            opt.step()
    delta = {
        k: max(
            (w - x).detach().abs().max().item()
            for w, x in zip(v, initial[k], strict=True)
        )
        for k, v in params.items()
    }
    return {"path": history, "delta": delta, "solve": solution}


def verify():
    d = json.loads((OUT / "summary.json").read_text())
    paths = actor_files(OUT)
    baseline = reference.validate("binary")
    if not (
        d["config"] == config()
        and d["checkpoint"] == digest(OUT / "joint.pt")
        and d["actors"] == list(map(digest, paths))
        and d["control"] == baseline["actors"]
        and len(d["path"]) == STEPS + 2
        and all(valid_step(s) and 0 < s["comparison"] < 100 for s in d["path"])
        and all(x > 0 for x in d["delta"].values())
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["path"][-1]["draft"][1]) < 1e-5
    ):
        raise ValueError("unverified policy")
    return paths


def train():
    import torch

    torch.set_num_threads(3)
    stamp = config()
    if (OUT / "summary.json").exists():
        return verify()
    with TemporaryDirectory(dir=rm.ROOT) as folder:
        actor, rows, pair, signal = prepare(Path(folder))
        summary = update(actor, rows, pair)
    if config() != stamp:
        raise ValueError("changed training inputs")
    OUT.mkdir(exist_ok=True)
    paths = actor_files(OUT)
    for i, path in enumerate(paths):
        actor.export(path, i == 1, "mesh", draft=i == 2)
    torch.save({"model": actor.state_dict()}, OUT / "joint.pt")
    summary.update(
        label="mesh",
        signal=signal,
        config=stamp,
        control=reference.validate("binary")["actors"],
        actors=list(map(digest, paths)),
        checkpoint=digest(OUT / "joint.pt"),
    )
    write(OUT / "summary.json", summary)
    return verify()


if __name__ == "__main__":
    print("verified", train())
