"""Paired Canopy update. Only the external scalar and derived comparison labels change."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import canopy_fit as parent
import rise_rewards
from chord_fit import valid_step
from chord_loss import adjust, fork_loss, preferences
from loom_fit import RATE, STEPS, objective
from relay_cache import model_for
from rise_capture import ROOT
from soft_fit import actor_files
from span_data import Stream
from v9_collect import digest

FOLDER = ROOT / "rise"


def config():
    return {
        "reference": digest(parent.ROOT / "canopy/summary.json"),
        "trainer": digest(Path(__file__)),
        "payments": digest(rise_rewards.TABLE),
        "model": digest(rise_rewards.PACKAGE),
        "parent": parent.config("binary"),
    }


def relabel(parts, x, source, *, branched):
    cursor = 0
    if {path.stem for path, _ in parts} != set(source):
        raise ValueError("payoff split mismatch")
    for path, n in parts:
        a = np.asarray(source[path.stem], dtype=float)
        if branched:
            with np.load(path, allow_pickle=False) as d:
                a = a[d["game"]]
        elif a.shape != (1,):
            raise ValueError("expected one natural run")
        else:
            a = np.repeat(a, n)
        block = x["target"][cursor : cursor + n]
        if (
            len(a) != n
            or not np.all((0 <= a) & (a <= 1))
            or not np.array_equal(a > 0, block[:, 0])
        ):
            raise ValueError("payoff alignment")
        block[:, 1] = a
        cursor += n
    if cursor != len(x["target"]):
        raise ValueError("unused rows")


def prepare(folder, table):
    import torch

    from loom_batches import check, collate

    new = parent.data.load()
    rows = Stream([])
    parts, x, keep, info = parent.natural()
    relabel(parts, x, table["natural"], branched=False)
    info["selected"] = parent.append(folder, rows, parts, x, keep)
    del x
    print("natural", info["selected"], flush=True)
    parts, x, keep = parent.suffixes(new)
    relabel(parts, x, table["expanded"], branched=True)
    info["after_intervention"] = parent.append(folder, rows, parts, x, keep)
    del x
    info["errors"] = check(model_for("binary"), rows)
    decisions, labels = [], []
    for m, old in parent.groups(new):
        k = m["key"]
        split = "expanded" if k in table["expanded"] else "original"
        wins = old[:, :, 0]
        y = np.asarray(table[split][k]).reshape(wins.shape)
        if wins.shape[1] != 4 or not np.array_equal(wins, y > 0):
            raise ValueError("mismatched menu")
        decisions.append(parent.menu(m))
        labels.append([preferences(wins), preferences(y)])
    if len(labels) != 144:
        raise ValueError("missing menus")
    return (
        rows,
        info,
        (
            collate(decisions, None),
            torch.as_tensor(np.asarray(labels), dtype=torch.float32),
        ),
    )


def validate():
    ref = parent.validate("canopy")
    d = json.loads((FOLDER / "summary.json").read_text())
    if not (
        d["config"] == config()
        and d["training"] == ref["training"]
        and d["actors"] == list(map(digest, actor_files(FOLDER)))
        and d["checkpoint"] == digest(FOLDER / "joint.pt")
        and len(d["path"]) == STEPS + 2
        and d["menu_errors"] == ref["menu_errors"]
        and all(valid_step(v) and 0 < v["comparison"] < 100 for v in d["path"])
        and all(v > 0 for v in d["delta"].values())
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["path"][-1]["draft"][1]) < 1e-5
    ):
        raise ValueError("unverified actor")
    return d


def train():
    import torch

    from loom_batches import check
    from loom_net import groups

    torch.set_num_threads(3)
    if (FOLDER / "summary.json").exists():
        validate()
        return
    ref = parent.validate("canopy")
    stamp = config()
    with TemporaryDirectory(dir=ROOT) as folder:
        rows, info, pairs = prepare(Path(folder), rise_rewards.load())
        net = model_for("binary")
        errors = check(net, [pairs[0]])
        if info != ref["training"] or errors != ref["menu_errors"]:
            raise ValueError("training comparison needs identical input tensors")
        params = groups(net)
        before = {k: [w.detach().clone() for w in v] for k, v in params.items()}
        opt = torch.optim.Adam(
            [{"params": v, "lr": RATE[k]} for k, v in params.items()]
        )
        path = []
        for step in range(STEPS + 1):
            training = step < STEPS
            opt.zero_grad(set_to_none=True)
            out = objective(net, rows, 1, training)
            if not valid_step(out):
                raise ValueError("outside KL budget")
            out["comparison"] = fork_loss(net, pairs, 1, training)
            path.append(out)
            print(step, out, flush=True)
            if training:
                opt.step()
        solution = adjust(net, rows, pairs, 1)
        post = objective(net, rows, 1, False)
        post["comparison"] = fork_loss(net, pairs, 1, False)
        if not valid_step(post) or stamp != config():
            raise ValueError("unsafe or stale fit")
        path.append(post)
        movement = {
            k: max(
                (w - t).detach().abs().max().item()
                for w, t in zip(v, before[k], strict=True)
            )
            for k, v in params.items()
        }
        FOLDER.mkdir(exist_ok=True)
        for i, p in enumerate(actor_files(FOLDER)):
            net.export(p, i == 1, "rise", draft=i == 2)
        torch.save({"model": net.state_dict()}, FOLDER / "joint.pt")
        summary = {
            "config": stamp,
            "actors": list(map(digest, actor_files(FOLDER))),
            "training": info,
            "menu_errors": errors,
            "path": path,
            "solve": solution,
            "delta": movement,
            "checkpoint": digest(FOLDER / "joint.pt"),
        }
        (FOLDER / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        validate()
        print("saved", movement, flush=True)


if __name__ == "__main__":
    train()
