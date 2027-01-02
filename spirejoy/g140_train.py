"""Compare short and delayed outcomes with distinct follow-up training menus."""

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from random import Random

import numpy as np
import torch

import g138_model as model
import g138_train as prior
import g140_bank as bank
import g140_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_data import thaw
from g128_train import PRIVATE, optimize
from g134_target import target
from g134_train import compare
from g136_train import prepare
from g139_train import rotations
from v8_collect import digest

OUT = Path("results/graph140-training.json")
START = prior.START
BATCH = prior.BATCH


def origin():
    files = bank.source("train")["files"].copy()
    for path in (
        bank.mark("train"),
        START / "scratch.pt",
        "g140_train.py",
        "g140_play.py",
        "g140_runner.py",
        "g139_train.py",
        "g138_train.py",
        "g138_model.py",
        "g128_train.py",
        "g134_target.py",
        "g129_objective.py",
        "g134_train.py",
        "g136_train.py",
        "g128_data.py",
        "g26_model.py",
    ):
        files[str(path)] = digest(Path(path))
    return {"actor": play.stamp("guard"), "files": files}


def outcomes(values):
    # Column 4 is the average of clear*(1+J)/2, zero padded after a loss.
    r = prior.outcomes(values)
    x = np.asarray(values, dtype=np.float64)
    now = 0.7 * r["clear"] + 0.3 * r["quality"]
    three = 0.4 * x[:, :, 1] + 0.6 * x[:, :, 4]
    passed = x[:, :, 7]
    if (
        not np.isin(passed, [0, 1]).all()
        or (x[:, :, 4] > x[:, :, 1] + 1e-7).any()
        or (r["win"] > passed).any()
    ):
        raise ValueError("inconsistent post-action window")
    r.update(
        three=three,
        passed=passed,
        full=0.20 * now + 0.45 * three + 0.20 * passed + 0.15 * r["win"],
    )
    return r


def load(part, ref, trial=False):
    raw = []
    if trial:
        entries = (
            bank.read(p) for p in sorted(bank.mark(part).parent.glob("*.z"))[:64]
        )
    else:
        idx = json.loads(bank.mark(part).read_text())
        entries = (
            d for _, d in prior.records(bank.jobs(part), idx, bank.source(part), bank)
        )
    for rec in entries:
        p, h, s, act, _ = rec["job"]
        if s in play.TEST or part != p or act not in (1, 2, 3):
            raise ValueError("incorrect partition")
        for m in rec["menus"]:
            kind = m["role"]
            row = thaw(m["row"])
            if (
                m["caps"]
                or not row["sample"]
                or m["act"] != act
                or m["index"] != row["index"]
                or row["dtype"] != {"draft": 10, "play": 1, "prompt": 2}[kind]
                or len(m["values"][0]) != row["n_classes"]
            ):
                raise ValueError("invalid example")
            raw.append(
                (
                    dict(
                        role="draft" if kind == "draft" else "combat",
                        family=kind,
                        hero=h,
                        opening=s,
                        tag=act,
                        index=m["index"],
                        **outcomes(m["values"]),
                    ),
                    row,
                )
            )
    return prepare(raw, ref)


def scales(data):
    return {
        tag: {
            role: max(
                0.02,
                float(
                    np.sqrt(
                        np.mean(
                            [t[tag].mean(0).var() for t in data if t["family"] == role]
                        )
                    )
                ),
            )
            for role in ("play", "prompt", "draft")
        }
        for tag in ("single", "full")
    }


def label(data, scale):
    counts = Counter()
    for t in data:
        t["targets"] = {}
        cards = t["case"][2].eq(17).numpy()
        for tag in ("single", "full"):
            tau = scale[tag][t["family"]]
            p = t["p"]
            if t["role"] == "draft" and cards.sum() > 1:
                y = rotations(t[tag], p, cards, tau)[1][0]
            else:
                y = target(t[tag], p, tau)
            t["targets"][tag] = torch.tensor(y, dtype=torch.float32)
        counts[t["family"]] += 1
        counts[t["family"] + "_changed"] += int(
            not torch.allclose(*t["targets"].values(), atol=1e-6, rtol=0)
        )
        counts["trials"] += t["win"].size
        counts["win_trials"] += int(t["win"].sum())
        counts["win_menus"] += int(t["win"].any())
    return counts


def plan(data, trial=False):
    pools = defaultdict(list)
    for i, r in enumerate(data):
        pools[r["tag"], r["family"], r["hero"]].append(i)
    rng = Random(140009)
    schedule = []
    stages = [3] * 4 if trial else [1] * 128 + [2] * 112 + [3] * 16
    rng.shuffle(stages)
    for stage in stages:
        batch = {"draft": [], "combat": []}
        for family, n in (("draft", 8), ("play", 4), ("prompt", 4)):
            for h in bank.HEROES:
                pool = pools[stage, family, h]
                if not pool:
                    if not trial:
                        raise ValueError(("empty training stratum", stage, family, h))
                    pool = [i for i, r in enumerate(data) if r["family"] == family]
                batch["draft" if family == "draft" else "combat"].extend(
                    rng.choices(pool, k=n)
                )
        schedule.append(batch)
    return schedule


def fit(ref, data, trial=False):
    schedule = plan(data, trial)
    nets = {k: deepcopy(ref) for k in ("local", "joint")}
    opts = {k: optimize(net) for k, net in nets.items()}
    links = {}
    for k, opt in opts.items():
        param = torch.nn.Parameter(torch.zeros(10, 32), requires_grad=True)
        links[k] = param
        if param.requires_grad:
            opt.add_param_group({"params": [param], "lr": 0.01})
    history = []
    exposure = Counter()
    for step, ordered in enumerate(schedule):
        if trial and step >= 4:
            break
        if step % 16 == 0:
            stats = {k: Counter() for k in nets}
        for role, ids in ordered.items():
            for j in ids:
                x = data[j]
                exposure[f"{x['family']}/{x['tag']}/{x['hero']}"] += 1
        for k, m in nets.items():
            batch = ordered
            opt = opts[k]
            opt.zero_grad(set_to_none=True)
            for role in ("draft", "combat"):
                prior.objective(
                    m, links[k], [data[j] for j in batch[role]], k, stats[k]
                )
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 0.5, error_if_nonfinite=True
                )
            opt.step()
        if (step + 1) % 16 == 0:
            history.append(
                {k: {u: r / 16 for u, r in v.items()} for k, v in stats.items()}
            )
            print(step + 1, history[-1]["joint"], flush=True)
    for a, b in [("joint", "local")]:
        if not trial and all(
            torch.equal(t, nets[b].state_dict()[n])
            for n, t in nets[a].state_dict().items()
            if n.startswith(PRIVATE["combat"])
        ):
            raise ValueError("training had no effect on combat")
        if not links[a].count_nonzero() or not links[b].count_nonzero():
            raise ValueError("missing treatment")
    return nets, links, history, exposure


def run(mode):
    if mode not in ("fit", "reproduce", "smoke"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin() if mode != "smoke" else {}
    ref = read_net(START).requires_grad_(False)
    data, errors = load("train", ref, mode == "smoke")
    scale = scales(data)
    if any(t["opening"] in play.TEST for t in data):
        raise ValueError("overlap")
    intervention = label(data, scale)
    nets, links, history, exposure = fit(ref, data, mode == "smoke")
    results = {}
    for k, net in nets.items():
        delta = compare(ref, net)
        if mode == "smoke":
            print(k, delta, errors)
            continue
        folder = play.folder(play.ARMS[k])
        probes = play.PROBES if k == "joint" else {}
        if mode == "fit" and not folder.exists():
            checkpoint(net, folder)
            model.write(folder, links[k], probes)
        saved, w = model.read(folder)
        if not torch.equal(w, links[k]) or any(
            not torch.equal(model.read(folder, n)[1], w * r) for n, r in probes.items()
        ):
            raise ValueError("changed projection")
        if not all(
            torch.equal(t, saved.state_dict()[n]) for n, t in net.state_dict().items()
        ):
            raise ValueError("different policy")
        results[k] = {
            "changed": delta,
            "input_norm": float(w.norm()),
            "probes": {key: digest(folder / (key + ".json")) for key in probes},
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if mode == "smoke":
        return
    if src != origin():
        raise ValueError("source drift")
    doc = {
        "inputs": src,
        "intervention": intervention,
        "scale": scale,
        "errors": errors,
        "steps": len(history) * 16,
        "batch": BATCH,
        "history": history,
        "exposure": exposure,
        "artifacts": results,
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != doc:
            raise ValueError("changed training record")
        print("reproduced both fits and training record")
    else:
        OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
