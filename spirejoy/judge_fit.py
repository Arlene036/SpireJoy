"""Paired end-of-run PPO with projected fork comparisons and a constrained readout."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import judge_score
import weave_fit
from axis_rollout import OPENINGS
from chord_extend import more
from chord_fit import config as paired_config
from chord_fit import valid_step
from chord_fit import validate as comparison
from chord_loss import adjust, fork_loss, preferences
from junction_data import load, menu
from loom_fit import RATE, STEPS, objective
from prism_cache import ROUTES
from relay_cache import model_for, paths
from relay_data import centered, targets
from soft_fit import actor_files
from span_data import Stream, unpack
from v9_collect import ROLES, digest

LABEL = "judge"


def inputs(label):
    if label == "recur":
        import recur_score

        return recur_score
    if label == "proof":
        import proof_score

        return proof_score
    if label == LABEL:
        return judge_score
    raise ValueError("unknown terminal model")


def config(label):
    source = inputs(label)
    cfg = paired_config("chord")
    cfg["terminal_source"] = digest(source.OUTPUT)
    cfg["sources"]["judge_fit"] = digest(Path(__file__))
    cfg["scorer"] = source.scores()["sources"]
    return cfg


def batch(label=LABEL):
    import torch

    from loom_batches import collate

    forks = inputs(label).scores()["forks"]
    data = load()
    extras = more(data)
    if set(forks) != {r["key"] for r in data}:
        raise ValueError("wrong sample")
    b = collate([menu(r) for r in data], None)
    k, n = b["legal"].shape
    y = torch.full((k, 2, n, n), 0.5)
    for j, m in enumerate(data):
        key = m["key"]
        win = np.asarray(m["outcomes"] + extras.get(key, []))[:, :, 0]
        r = np.asarray(forks[key])
        if (
            win.shape != r.shape
            or not np.array_equal(win, r > 0)
            or np.any(r > win)
            or np.any(r < 0)
        ):
            raise ValueError("unmatched outcomes")
        w = m["n"]
        y[j, 0, :w, :w] = torch.tensor(preferences(win))
        y[j, 1, :w, :w] = torch.tensor(preferences(r))
    return b, y


def prepare(folder, label=LABEL):
    # Replace the old scalar before any advantage estimation or optimizer work.
    records = inputs(label).scores()["natural"]
    parts, x, stats = targets("binary", OPENINGS)
    cursor = 0
    jobs = iter(parts)
    for role in ROLES:
        for opening in OPENINGS:
            files, block = paths("binary", role, opening)
            stamp, r = records[files[0].stem]
            path, n = next(jobs)
            segment = slice(cursor, cursor + n)
            if (
                block != path
                or digest(files[0]) != stamp
                or not 0 <= r <= 1
                or not np.all(x["target"][segment, 0] == float(r > 0))
            ):
                raise ValueError("bad terminal payment")
            x["target"][segment, 1] = r
            cursor += n
    if cursor != len(x["route"]):
        raise ValueError("missing targets")
    adv, weights = centered(x)
    routes = x["route"]
    del x
    rows = Stream([])
    pending = [[] for _ in ROUTES]
    cursor = 0
    for path, n in parts:
        segment = slice(cursor, cursor + n)
        for route, row in zip(
            routes[segment], unpack(path, adv[segment], weights[segment]), strict=True
        ):
            row["route"] = int(route)
            pending[route].append(row)
        cursor += n
        for chunk in pending:
            if len(chunk) >= 3000:
                rows.write(folder, chunk)
    for chunk in pending:
        if chunk:
            rows.write(folder, chunk)
    return rows, stats


def validate(label=LABEL):
    folder = inputs(label).OUTPUT.parent / label
    d = json.loads((folder / "summary.json").read_text())
    weave_fit.check_comparator(d["training"])
    expected = config(label)
    # Archived checkpoints predate the new routing. Accept their exact
    # published weights and trainer digest while still checking every input.
    if label in (LABEL, "proof") and d["config"] != expected:
        prior = json.loads(Path(f"results/{label}.json").read_text())["training"][label]
        if d["checkpoint"] == prior["checkpoint"] and d["actors"] == prior["actors"]:
            expected["sources"]["judge_fit"] = prior["config"]["sources"]["judge_fit"]

    if not (
        d["label"] == label
        and d["config"] == expected
        and d["actors"] == list(map(digest, actor_files(folder)))
        and d["checkpoint"] == digest(folder / "joint.pt")
        and len(d["path"]) == STEPS + 2
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["final"]["draft"][1]) < 1e-5
        and d["final"] == d["path"][-1]
        and all(valid_step(t) and 0 < t["comparison"] < 100 for t in d["path"])
        and all(v > 0 for v in d["delta"].values())
        and all(0 <= v <= 0.003 for v in (*d["training"]["errors"], *d["menu_errors"]))
    ):
        raise ValueError("invalid paired fit")
    return d


def fit(label, rows, info, pairs):
    import torch

    from loom_batches import check
    from loom_net import groups

    folder = inputs(label).OUTPUT.parent / label
    if (folder / "summary.json").exists():
        if validate(label)["training"] != info:
            raise ValueError("mismatched natural sample")
        return
    cfg = config(label)
    col = 1
    model = model_for("binary")
    params = groups(model)
    before = {k: [w.detach().clone() for w in v] for k, v in params.items()}
    opt = torch.optim.Adam([{"params": v, "lr": RATE[k]} for k, v in params.items()])
    err = check(model, [pairs[0]])
    history = []
    snapshot = None
    for j in range(STEPS + 1):
        train = j < STEPS
        for trial in range(7):
            opt.zero_grad(set_to_none=True)
            t = objective(model, rows, col, train)
            if valid_step(t):
                break
            if snapshot is None:
                raise ValueError("bad initial KL")
            with torch.no_grad():
                for k, v in params.items():
                    for p, q in zip(v, snapshot[k], strict=True):
                        p.lerp_(q, 0.5)
        else:
            raise ValueError("unsafe step")
        t["halvings"] = trial
        t["comparison"] = fork_loss(model, pairs, col, train)
        history.append(t)
        print(label, j, t, flush=True)
        if train:
            snapshot = {k: [w.detach().clone() for w in v] for k, v in params.items()}
            opt.step()
    result = adjust(model, rows, pairs, col)
    print(label, "solve", result, flush=True)
    post = {**history[-1]}
    post["draft"] = objective(model, (b for b in rows if b["route"] == 0), col, False)[
        "draft"
    ]
    post["comparison"] = fork_loss(model, pairs, col, False)
    if not valid_step(post) or abs(result["after"]["slope"] - 1) >= 1e-5:
        raise ValueError("unsafe readout")
    history.append(post)
    delta = {
        k: max(
            (p.detach() - q).abs().max().item()
            for p, q in zip(v, before[k], strict=True)
        )
        for k, v in params.items()
    }
    if cfg != config(label):
        raise ValueError("fit inputs changed")
    folder.mkdir(exist_ok=True)
    for i, path in enumerate(actor_files(folder)):
        model.export(path, i == 1, label, draft=i == 2)
    torch.save({"model": model.state_dict()}, folder / "joint.pt")
    d = {
        "label": label,
        "config": cfg,
        "actors": list(map(digest, actor_files(folder))),
        "checkpoint": digest(folder / "joint.pt"),
        "training": info,
        "menu_errors": err,
        "delta": delta,
        "solve": result,
        "path": history,
        "final": history[-1],
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(d, allow_nan=False, indent=2) + "\n")
    tmp.replace(folder / "summary.json")
    validate(label)
    print("saved", label, flush=True)


def main(label=LABEL):
    import torch

    from loom_batches import check

    torch.set_num_threads(3)
    with TemporaryDirectory(dir=inputs(label).OUTPUT.parent) as f:
        rows, stats = prepare(Path(f), label)
        stats["errors"] = check(model_for("binary"), rows)
        for other in ("binary", "chord"):
            if comparison(other)["training"] != stats:
                raise ValueError("unmatched control")
        print("natural batch checked", stats["errors"], flush=True)
        fit(label, rows, stats, batch(label))


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument(
        "label", choices=["judge", "proof", "recur"], nargs="?", default=LABEL
    )
    main(cli.parse_args().label)
