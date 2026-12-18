"""Equal-mass PPO on the original runs and the stochastic post-intervention decisions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import canopy_data as data
import canopy_rewards as offline
import recur_score
from axis_rollout import OPENINGS
from canopy_collect import ROOT
from chord_extend import more
from chord_fit import config as paired_config
from chord_fit import valid_step
from chord_loss import adjust, fork_loss, preferences
from junction_data import load, menu
from loom_cache import PROBS
from loom_fit import RATE, STEPS, objective
from prism_cache import ROUTES
from relay_cache import model_for, paths
from relay_data import centered, targets
from soft_fit import actor_files
from span_data import Stream, unpack
from v9_collect import ROLES, digest

LABELS = ("binary", "canopy")


def config(label):
    cfg = paired_config(("binary", "chord")[LABELS.index(label)])
    cfg["sources"]["canopy_fit"] = digest(Path(__file__))
    cfg["suffixes"] = digest(data.FIT)
    cfg["selection"] = list(PROBS)
    cfg["suffix_mass"] = 0.5
    if label == "canopy":
        cfg["terminal_source"] = digest(offline.TABLE)
        cfg["distribution"] = digest(offline.DISTRIBUTION)
        cfg["job"] = digest(Path(offline.__file__))
        cfg["scorer"] = recur_score.scores()["sources"]
    return cfg


def groups(new):
    old = load()
    extra = more(old)
    table = offline.load()
    forks = table["original"]
    keys = {r["key"] for r in old}
    if keys != set(forks) or keys.intersection(r["key"] for r in new):
        raise ValueError("wrong or overlapping menu roots")
    for r in old:
        k = r["key"]
        wins = np.asarray(r["outcomes"] + extra.get(k, []))[:, :, 0]
        yield r, np.stack([wins, np.asarray(forks[k]).reshape(wins.shape)], axis=-1)
    for r in new:
        yield r, suffix_targets(r, table).reshape(-1, r["n"], 2)


def batch(new):
    import torch

    from loom_batches import collate

    decisions, contrasts = [], []
    for r, payoffs in groups(new):
        if (
            r["n"] != 4
            or not np.array_equal(payoffs[:, :, 0], payoffs[:, :, 1] > 0)
            or not ((payoffs >= 0) & (payoffs <= 1)).all()
        ):
            raise ValueError("unmatched terminal outcomes")
        decisions.append(menu(r))
        contrasts.append([preferences(payoffs[:, :, j]) for j in (0, 1)])
    return collate(decisions, None), torch.as_tensor(
        np.asarray(contrasts), dtype=torch.float32
    )


def natural():
    records = recur_score.scores()["natural"]
    payments = offline.load()["natural"]
    parts, x, stats = targets("binary", OPENINGS)
    cursor = 0
    jobs = iter(parts)
    keep = np.zeros(len(x["route"]), dtype=bool)
    for hero, role in enumerate(ROLES):
        for opening in OPENINGS:
            files, block = paths("binary", role, opening)
            stamp, _ = records[files[0].stem]
            (r,) = payments[files[0].stem]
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
            rng = np.random.default_rng([opening, hero, 381])
            keep[segment] = rng.random(n) < np.take(PROBS, x["route"][segment])
            cursor += n
    if cursor != len(keep):
        raise ValueError("missing natural targets")
    return parts, x, keep, stats


def suffix_targets(m, table):
    wins = np.asarray(m["payoffs"])[:, 0]
    amounts = np.asarray(table["expanded"][m["key"]])
    if not np.array_equal(wins, amounts > 0):
        raise ValueError("inconsistent terminal flags")
    return np.stack([wins, amounts], axis=-1)


def suffixes(new):
    table = offline.load()
    parts, blocks = [], []
    for m in new:
        role, start = m["key"].split("-")
        path = data.CACHE / (m["key"] + ".npz")
        if digest(path) != m["cache"]:
            raise ValueError("changed suffix tokens")
        with np.load(path, allow_pickle=False) as d:
            n = len(d["game"])
            if (
                n != m["decisions"]
                or np.any(d["game"] < 0)
                or np.any(d["game"] >= len(m["payoffs"]))
            ):
                raise ValueError("invalid suffix index")
            blocks.append(
                {
                    "state": d["state"],
                    "route": d["route"],
                    "target": suffix_targets(m, table)[d["game"]],
                    "fold": np.full(n, int(start) % 4),
                    "hero": np.full(n, ROLES.index(role)),
                }
            )
            parts.append((path, n))
    x = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    return parts, x, np.ones(len(x["route"]), dtype=bool)


def weighted(x, keep):
    adv, weights = np.zeros_like(x["target"], dtype=float), np.zeros(len(keep))
    adv[keep], weights[keep] = centered({k: a[keep] for k, a in x.items()})
    weights *= 0.5
    counts = {}
    for j, role in enumerate(ROLES):
        counts[role] = {}
        for k, route in enumerate(ROUTES):
            mask = (x["hero"] == j) & (x["route"] == k) & keep
            if not np.isclose(weights[mask].sum(), 0.25):
                raise ValueError("unbalanced sample")
            counts[role][route] = int(mask.sum())
    return adv, weights, counts


def append(folder, rows, parts, x, keep):
    adv, weights, counts = weighted(x, keep)
    pending = [[] for _ in ROUTES]
    cursor = 0
    for path, n in parts:
        segment = slice(cursor, cursor + n)
        for selected, route, row in zip(
            keep[segment],
            x["route"][segment],
            unpack(path, adv[segment], weights[segment]),
            strict=True,
        ):
            if selected:
                row["route"] = int(route)
                pending[route].append(row)
        cursor += n
        for chunk in pending:
            if len(chunk) >= 2400:
                rows.write(folder, chunk)
    for chunk in pending:
        if chunk:
            rows.write(folder, chunk)
    if cursor != len(keep):
        raise ValueError("missing training rows")
    return counts


def prepare(folder, new):
    rows = Stream([])
    parts, x, keep, stats = natural()
    stats["selected"] = append(folder, rows, parts, x, keep)
    del x
    print("natural", stats["selected"], flush=True)
    stats["after_intervention"] = append(folder, rows, *suffixes(new))
    print("suffix", stats["after_intervention"], flush=True)
    return rows, stats


def validate(label):
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    expected = config(label)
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

    folder = ROOT / label
    if (folder / "summary.json").exists():
        if validate(label)["training"] != info:
            raise ValueError("mismatched natural sample")
        return
    cfg = config(label)
    col = LABELS.index(label)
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


def main():
    import torch

    from loom_batches import check

    torch.set_num_threads(3)
    new = data.load()
    with TemporaryDirectory(dir=ROOT) as f:
        rows, stats = prepare(Path(f), new)
        stats["errors"] = check(model_for("binary"), rows)
        print("behavior replay", stats["errors"], flush=True)
        pairs = batch(new)
        for label in LABELS:
            fit(label, rows, stats, pairs)


if __name__ == "__main__":
    main()
