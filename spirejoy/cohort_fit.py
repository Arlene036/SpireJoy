"""Jointly update both towers. Within each forced action compare only stochastic siblings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import canopy_fit as base
import cohort_rewards as rm
import tandem_data
import tandem_fit
from canopy_trial import DEV
from chord_fit import valid_step
from chord_loss import adjust, fork_loss, preferences
from cohort_rewards import ROOT
from junction_data import write
from loom_fit import RATE, STEPS, objective
from relay_cache import model_for
from rise_fit import relabel
from soft_fit import actor_files
from span_data import Stream, unpack
from v9_collect import ROLES, collect, digest
from wake_observe import BINARY

LABELS = ("binary", "cohort")


def siblings(target):
    """[stochastic replicate, intervention, objective]. No cross-option baseline."""
    y = np.asarray(target, dtype=float)
    if (
        y.shape != (3, 4, 2)
        or not ((0 <= y) & (y <= 1)).all()
        or not np.array_equal(y[:, :, 0], y[:, :, 1] > 0)
    ):
        raise ValueError("incomplete or unordered cohort")
    a = y - (np.roll(y, 1, axis=0) + np.roll(y, -1, axis=0)) / 2
    if not np.allclose(a.sum(axis=0), 0):
        raise ValueError("unbalanced siblings")
    return a


def suffix_batch(folder, rows, groups):
    paths = []
    contrasts = []
    heroes = []
    routes = []
    signal = np.zeros((2, 2), int)
    for m, y, cache in groups:
        hero = ROLES.index(m["key"].split("-")[0])
        path = cache / (m["key"] + ".npz")
        if digest(path) != m["cache"]:
            raise ValueError("changed branch")
        a = siblings(y)
        signal[hero] += (np.ptp(y, axis=0) > 0).sum(0)
        with np.load(path, allow_pickle=False) as d:
            idx = d["game"]
            if len(idx) != m["decisions"] or not ((0 <= idx) & (idx < 12)).all():
                raise ValueError("invalid child")
            contrasts.append(a.reshape(12, 2)[idx])
            paths.append((path, len(idx)))
            heroes.append(np.full(len(idx), hero))
            routes.append(d["route"])
    if len(paths) != 88:
        raise ValueError("incomplete suffix batch")
    adv = np.concatenate(contrasts)
    who = np.concatenate(heroes)
    route = np.concatenate(routes)
    weights = np.zeros(len(who))
    counts = {}
    for i, h in enumerate(ROLES):
        counts[h] = {}
        for j, t in enumerate(base.ROUTES):
            mask = (who == i) & (route == j)
            n = int(mask.sum())
            if n == 0:
                raise ValueError("empty group")
            counts[h][t] = n
            rms = np.sqrt(np.mean(adv[mask] ** 2, axis=0))
            adv[mask] /= np.maximum(1e-6, rms)
            weights[mask] = 0.25 / n
    if not np.isfinite(adv).all() or not (weights > 0).all():
        raise ValueError("invalid weight")
    pending = [[] for _ in base.ROUTES]
    i = 0
    for path, n in paths:
        sl = slice(i, i + n)
        for k, row in zip(route[sl], unpack(path, adv[sl], weights[sl]), strict=True):
            row["route"] = int(k)
            pending[k].append(row)
        i += n
        for chunk in pending:
            if len(chunk) >= 2400:
                rows.write(folder, chunk)
    for chunk in pending:
        if chunk:
            rows.write(folder, chunk)
    return counts, signal.tolist()


def prepare(folder):
    import torch

    from loom_batches import check, collate

    table = rm.load()
    rows = Stream([])
    parts, x, keep, info = base.natural()
    relabel(parts, x, table["natural"], branched=False)
    info["selected"] = base.append(folder, rows, parts, x, keep)
    del parts, x, keep
    print("natural", info["selected"], flush=True)
    groups = []
    labels = []
    decisions = []
    for m, old in base.groups(base.data.load()):
        k = m["key"]
        split = "expanded" if k in table["expanded"] else "original"
        w = old[:, :, 0]
        y = np.asarray(table[split][k]).reshape(w.shape)
        if w.shape[1] != 4 or not np.array_equal(w, y > 0):
            raise ValueError("unmatched intervention")
        labels.append([preferences(w), preferences(y)])
        decisions.append(base.menu(m))
        if split == "expanded":
            groups.append((m, np.stack([w, y], -1), base.data.CACHE))
    for m in tandem_data.load():
        y = tandem_fit.options(m, table)
        groups.append((m, y, tandem_data.CACHE))
        labels.append([preferences(y[:, :, i]) for i in range(2)])
        decisions.append(base.menu(m))
    if len(labels) != 160 or len({(m["key"], m["idx"]) for m, _, _ in groups}) != 88:
        raise ValueError("missing menus")
    info["after_intervention"], signal = suffix_batch(folder, rows, groups)
    print("informative groups", signal, flush=True)
    info["errors"] = check(model_for("binary"), rows)
    return (
        rows,
        info,
        (
            collate(decisions, None),
            torch.as_tensor(np.asarray(labels), dtype=torch.float32),
        ),
        signal,
    )


def config():
    return {
        "source": digest(Path(__file__)),
        "payments": digest(rm.TABLE),
        "model": digest(rm.PACKAGE),
        "parent": tandem_fit.config("binary"),
    }


def validate(label):
    ref = tandem_fit.validate("binary")
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    if not (
        label in LABELS
        and d["label"] == label
        and d["config"] == config()
        and d["training"] == ref["training"]
        and d["menu_errors"] == ref["menu_errors"]
        and d["actors"] == list(map(digest, actor_files(folder)))
        and d["checkpoint"] == digest(folder / "joint.pt")
        and len(d["path"]) == STEPS + 2
        and all(valid_step(s) and 0 < s["comparison"] < 100 for s in d["path"])
        and all(x > 0 for x in d["delta"].values())
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["path"][-1]["draft"][1]) < 1e-5
    ):
        raise ValueError("unverified joint update")
    return d


def fit(label, rows, info, pairs, signal, stamp):
    import torch

    from loom_batches import check
    from loom_net import groups

    folder = ROOT / label
    if (folder / "summary.json").exists():
        return validate(label)
    col = LABELS.index(label)
    net = model_for("binary")
    ref = tandem_fit.validate("binary")
    errors = check(net, [pairs[0]])
    if info != ref["training"] or errors != ref["menu_errors"]:
        raise ValueError("different training population")
    params = groups(net)
    initial = {k: [w.detach().clone() for w in v] for k, v in params.items()}
    opt = torch.optim.Adam([{"params": v, "lr": RATE[k]} for k, v in params.items()])
    history = []
    for step in range(STEPS + 2):
        train = step < STEPS
        if step == STEPS + 1:
            solution = adjust(net, rows, pairs, col)
        opt.zero_grad(set_to_none=True)
        out = objective(net, rows, col, train)
        out["comparison"] = fork_loss(net, pairs, col, train)
        print(label, step, out, flush=True)
        if not valid_step(out):
            raise ValueError("outside trust region")
        if train:
            opt.step()
        history.append(out)
    delta = {
        k: max(
            (w - t).detach().abs().max().item()
            for w, t in zip(v, initial[k], strict=True)
        )
        for k, v in params.items()
    }
    if config() != stamp:
        raise ValueError("changed data")
    folder.mkdir(exist_ok=True)
    for i, p in enumerate(actor_files(folder)):
        net.export(p, i == 1, label, draft=i == 2)
    torch.save({"model": net.state_dict()}, folder / "joint.pt")
    write(
        folder / "summary.json",
        {
            "label": label,
            "config": stamp,
            "actors": list(map(digest, actor_files(folder))),
            "training": info,
            "signal": signal,
            "menu_errors": errors,
            "path": history,
            "solve": solution,
            "delta": delta,
            "checkpoint": digest(folder / "joint.pt"),
        },
    )
    return validate(label)


def train():
    import torch

    torch.set_num_threads(3)
    stamp = config()
    with TemporaryDirectory(dir=ROOT) as d:
        data = prepare(Path(d))
        for label in LABELS:
            print("saved", label, fit(label, *data, stamp)["delta"], flush=True)


def actors(label):
    if label in LABELS:
        validate(label)
        return actor_files(ROOT / label)
    if label not in ("build", "combat"):
        raise ValueError("unsupported actor")
    win, joy = map(actors, LABELS)
    return [joy[0], win[1], joy[2]] if label == "build" else [win[0], joy[1], win[2]]


def check_eval(label):
    folder = ROOT / ("eval-" + label)
    if json.loads((folder / "config.json").read_text()) != [
        "trace-eval",
        *map(digest, [BINARY, *actors(label)]),
        list(DEV),
    ] or {p.stem for p in folder.glob("*.gz")} != {
        f"{h}-{s}" for h in ROLES for s in DEV
    }:
        raise ValueError("incomplete paired run")
    return folder


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--eval", choices=[*LABELS, "build", "combat"])
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    if args.eval:
        policy = actors(args.eval)
        collect(
            ROOT / ("eval-" + args.eval),
            policy[:2],
            DEV,
            "trace-eval",
            args.jobs,
            actor=BINARY,
            draft=policy[2],
        )
        print("verified", check_eval(args.eval))
    else:
        train()
