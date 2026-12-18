"""Joint, on-policy PPO. Compare only the terminal signal against win-only PPO."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import relay_fit
from axis_rollout import OPENINGS
from flux_observe import BINARY, original
from flux_reward import possible, term
from loom_fit import LIMIT, RATE, STEPS, objective
from loom_reward import Loom
from prism_cache import ROUTES
from relay_cache import model_for, paths, wait_for
from relay_data import centered, targets
from soft_fit import actor_files
from span_data import Stream, unpack
from v9_collect import ROLES, digest, read
from weave_capture import OBS, ROOT
from weave_reward import observe, terminal

FIT = ROOT / "weave"


def config():
    c = relay_fit.config("relay")
    for stem in (
        "weave_fit",
        "weave_capture",
        "weave_reward",
        "flux_observe",
        "flux_reward",
        "relay_trace",
        "span_trace",
    ):
        c["sources"][stem] = digest(Path(stem + ".py"))
    c.update(observer=digest(BINARY), observations=digest(OBS))
    return c


def updated(parts, x, stats):
    observed = json.loads(OBS.read_text())
    if observed["source"] != stats["source"] or observed["program"] != digest(BINARY):
        raise ValueError("wrong replay")
    cursor = 0
    change = {}
    jobs = iter(parts)
    for role in ROLES:
        counter = Counter()
        rule = Loom(role)
        for seed, row in zip(OPENINGS, observed["roles"][role], strict=True):
            files, block = paths("binary", role, seed)
            (g,) = read(files[0])
            before = rule.terms(g)
            if row["seed"] != seed:
                raise ValueError("misaligned opening")
            if row["replayed"]:
                path = ROOT / "train" / f"{role}-{seed}.json.gz"
                if digest(path) != row["raw"]:
                    raise ValueError("wrong terminal observations")
                trace = json.loads(gzip.decompress(path.read_bytes()))
                active, facts = observe(trace, True)
                if term(trace) != row["delayed"] or original(trace) != g:
                    raise ValueError("trajectory changed")
            else:
                active, facts = observe(g, False)
            after = terminal(before, active)
            source, n = next(jobs)
            sample = slice(cursor, cursor + n)
            may = g["won"] and any(map(possible, g["bosses"].values()))
            if not (
                source == block
                and row["trace"] == digest(files[0])
                and np.all(x["target"][sample] == before[:2])
                and row["replayed"] == may
                and (may or row["delayed"] == 0)
                and 0 <= after <= before[0]
            ):
                raise ValueError("unaligned episodes")
            x["target"][sample, 1] = after
            cursor += n
            counter.update(
                episodes=1,
                observed=int(may),
                matched=int(row["delayed"] > 0),
                active=int(active > 0),
                paired=int(facts["pair"] > 0),
                fresh_active=int(facts["fresh_active"] > 0),
                changed=int(after != before[1]),
                reward=after,
                active_sum=active,
            )
        change[role] = dict(counter)
    if (
        cursor != len(x["route"])
        or next(jobs, None) is not None
        or not any(v["changed"] for v in change.values())
    ):
        raise ValueError("empty intervention or row loss")
    return change


def prepare(folder):
    parts, x, stats = targets("binary", OPENINGS)
    change = updated(parts, x, stats)
    print("reward impact", change, flush=True)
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
    return rows, stats, change


def check_comparator(stats):
    old = relay_fit.validate("relay")["training"]
    if {k: v for k, v in stats.items() if k != "errors"} != {
        k: v for k, v in old.items() if k != "errors"
    }:
        raise ValueError("different training games or observations")


def validate():
    d = json.loads((FIT / "summary.json").read_text())
    check_comparator(d["training"])
    if not (
        d["label"] == "weave"
        and d["config"] == config()
        and d["actors"] == list(map(digest, actor_files(FIT)))
        and d["checkpoint"] == digest(FIT / "joint.pt")
        and len(d["path"]) == STEPS + 1
        and d["final"] == d["path"][-1]
        and all(
            t["ranking"] == 0
            and all(-1e-6 <= t[k][1] <= limit for k, limit in LIMIT.items())
            for t in d["path"]
        )
        and all(v > 0 for v in d["delta"].values())
        and all(0 <= v <= 0.003 for v in d["training"]["errors"])
    ):
        raise ValueError("invalid Weave trial")
    return d


def train(timeout):
    import torch

    from loom_batches import check
    from loom_net import groups

    wait_for(OBS, timeout)
    wait_for(relay_fit.FIT / "relay" / "summary.json", timeout)
    if (FIT / "summary.json").exists():
        validate()
        return
    torch.set_num_threads(2)
    with TemporaryDirectory(dir=ROOT) as folder:
        rows, stats, change = prepare(Path(folder))
        check_comparator(stats)
        model = model_for("binary")
        stats["errors"] = check(model, rows)
        parts = groups(model)
        original = {k: [p.detach().clone() for p in v] for k, v in parts.items()}
        opt = torch.optim.Adam([{"params": v, "lr": RATE[k]} for k, v in parts.items()])
        history = []
        for j in range(STEPS + 1):
            opt.zero_grad(set_to_none=True)
            t = objective(model, rows, 1, j < STEPS)
            if t["ranking"] != 0 or not all(
                -1e-6 <= t[k][1] <= v for k, v in LIMIT.items()
            ):
                raise ValueError("unsafe step")
            print("weave", j, t, flush=True)
            history.append(t)
            if j < STEPS:
                opt.step()
        delta = {
            k: max(
                (p.detach() - q).abs().max().item()
                for p, q in zip(v, original[k], strict=True)
            )
            for k, v in parts.items()
        }
        if not all(v > 0 for v in delta.values()):
            raise ValueError("no update")
        FIT.mkdir(parents=True, exist_ok=True)
        b, c, d = actor_files(FIT)
        model.export(b, False, "weave")
        model.export(c, True, "weave")
        model.export(d, False, "weave", draft=True)
        torch.save({"model": model.state_dict()}, FIT / "joint.pt")
        out = {
            "label": "weave",
            "config": config(),
            "actors": list(map(digest, (b, c, d))),
            "checkpoint": digest(FIT / "joint.pt"),
            "training": stats,
            "change": change,
            "delta": delta,
            "final": history[-1],
            "path": history,
        }
        tmp = FIT / "summary.tmp"
        tmp.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")
        tmp.replace(FIT / "summary.json")
        validate()
    print("saved weave", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--timeout", type=int, default=0)
    args = cli.parse_args()
    train(args.timeout)
