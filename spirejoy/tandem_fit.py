"""Controlled joint update with an external terminal evaluator and matching fork payments."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import canopy_fit as parent
import tandem_data
from chord_fit import valid_step
from chord_loss import adjust, fork_loss, preferences
from loom_fit import RATE, STEPS, objective
from relay_cache import model_for
from rise_fit import relabel
from soft_fit import actor_files
from span_data import Stream
from tandem_collect import ROOT
from v9_collect import ROLES, digest

LABELS = ("binary", "tandem")


def options(m, table):
    w = np.asarray(m["wins"]).reshape(3, 4)
    y = w if table is None else np.asarray(table["density"][m["key"]]).reshape(w.shape)
    if not np.array_equal(w, y > 0) or not ((0 <= y) & (y <= 1)).all():
        raise ValueError("invalid density menu")
    return np.stack([w, y], axis=-1)


def prepare(folder, table):
    import torch

    from loom_batches import check, collate

    new = parent.data.load()
    rows = Stream([])
    parts, x, keep, info = parent.natural()
    if table is not None:
        relabel(parts, x, table["natural"], branched=False)
    else:
        x["target"][:, 1] = x["target"][:, 0]
    info["selected"] = parent.append(folder, rows, parts, x, keep)
    del x
    print("natural", info["selected"], flush=True)
    parts, x, keep = parent.suffixes(new)
    if table is not None:
        relabel(parts, x, table["expanded"], branched=True)
    more = tandem_data.load()
    blocks = [x]
    if table is not None and {m["key"] for m in more} != set(table["density"]):
        raise ValueError("incomplete density payments")
    for m in more:
        k = m["key"]
        role, start = k.split("-")
        path = tandem_data.CACHE / (k + ".npz")
        target = options(m, table).reshape(-1, 2)
        with np.load(path, allow_pickle=False) as d:
            n = len(d["game"])
            if n != m["decisions"] or not np.all(
                (0 <= d["game"]) & (d["game"] < len(target))
            ):
                raise ValueError("bad suffix indices")
            parts.append((path, n))
            blocks.append(
                {
                    "state": d["state"],
                    "route": d["route"],
                    "target": target[d["game"]],
                    "fold": np.full(n, int(start) % 4),
                    "hero": np.full(n, ROLES.index(role)),
                }
            )
    if not keep.all():
        raise ValueError("unexpected downsampling")
    x = {k: np.concatenate([b[k] for b in blocks]) for k in x}
    del blocks
    keep = np.ones(len(x["route"]), dtype=bool)
    if table is None:
        x["target"][:, 1] = x["target"][:, 0]
    info["after_intervention"] = parent.append(folder, rows, parts, x, keep)
    del x
    info["errors"] = check(model_for("binary"), rows)
    decisions, labels = [], []
    for m, old in parent.groups(new):
        k = m["key"]
        split = (
            "expanded" if table is not None and k in table["expanded"] else "original"
        )
        wins = old[:, :, 0]
        y = wins if table is None else np.asarray(table[split][k]).reshape(wins.shape)
        if wins.shape[1] != 4 or not np.array_equal(wins, y > 0):
            raise ValueError("mismatched menu")
        decisions.append(parent.menu(m))
        labels.append([preferences(wins), preferences(y)])
    for m in more:
        v = options(m, table)
        decisions.append(parent.menu(m))
        labels.append([preferences(v[:, :, i]) for i in (0, 1)])
    if len(labels) != 160:
        raise ValueError("missing menus")
    return (
        rows,
        info,
        (
            collate(decisions, None),
            torch.as_tensor(np.asarray(labels), dtype=torch.float32),
        ),
    )


def config(label):
    if label not in LABELS:
        raise ValueError("unsupported actor")
    pay = {}
    if label == "tandem":
        import tandem_rewards as rm

        rm.verify()
        pay = {"payments": digest(rm.TABLE), "model": digest(rm.PACKAGE)}
    return {
        "reference": digest(parent.ROOT / "canopy/summary.json"),
        "trainer": digest(Path(__file__)),
        "relabel": digest(Path("rise_fit.py")),
        **pay,
        "density": digest(tandem_data.INDEX),
        "parent": parent.config("binary"),
    }


def validate(label):
    folder_out = ROOT / label
    ref = parent.validate("canopy")
    d = json.loads((folder_out / "summary.json").read_text())
    if not (
        d["config"] == config(label)
        and d["training"]["selected"] == ref["training"]["selected"]
        and max(d["training"]["errors"]) < 0.003
        and d["actors"] == list(map(digest, actor_files(folder_out)))
        and d["checkpoint"] == digest(folder_out / "joint.pt")
        and len(d["path"]) == STEPS + 2
        and max(d["menu_errors"]) < 0.003
        and all(valid_step(v) and 0 < v["comparison"] < 100 for v in d["path"])
        and all(v > 0 for v in d["delta"].values())
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["path"][-1]["draft"][1]) < 1e-5
    ):
        raise ValueError("unverified actor")
    return d


def train(label):
    col = LABELS.index(label)
    folder_out = ROOT / label
    import torch

    from loom_batches import check
    from loom_net import groups

    torch.set_num_threads(3)
    if (folder_out / "summary.json").exists():
        validate(label)
        return
    ref = parent.validate("canopy")
    stamp = config(label)
    with TemporaryDirectory(dir=ROOT) as folder:
        table = None
        if col:
            import tandem_rewards

            table = tandem_rewards.load()
        rows, info, pairs = prepare(Path(folder), table)
        net = model_for("binary")
        errors = check(net, [pairs[0]])
        if (
            info["selected"] != ref["training"]["selected"]
            or max([*errors, *info["errors"]]) >= 0.003
        ):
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
            out = objective(net, rows, col, training)
            if not valid_step(out):
                raise ValueError("outside KL budget")
            out["comparison"] = fork_loss(net, pairs, col, training)
            path.append(out)
            print(step, out, flush=True)
            if training:
                opt.step()
        solution = adjust(net, rows, pairs, col)
        post = objective(net, rows, col, False)
        post["comparison"] = fork_loss(net, pairs, col, False)
        if not valid_step(post) or stamp != config(label):
            raise ValueError("unsafe or stale fit")
        path.append(post)
        movement = {
            k: max(
                (w - t).detach().abs().max().item()
                for w, t in zip(v, before[k], strict=True)
            )
            for k, v in params.items()
        }
        folder_out.mkdir(exist_ok=True)
        for i, p in enumerate(actor_files(folder_out)):
            net.export(p, i == 1, label, draft=i == 2)
        torch.save({"model": net.state_dict()}, folder_out / "joint.pt")
        summary = {
            "config": stamp,
            "actors": list(map(digest, actor_files(folder_out))),
            "training": info,
            "menu_errors": errors,
            "path": path,
            "solve": solution,
            "delta": movement,
            "checkpoint": digest(folder_out / "joint.pt"),
        }
        (folder_out / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        validate(label)
        print("saved", movement, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=LABELS)
    train(cli.parse_args().label)
