"""Paired, stage-stratified two-tower updates on complete legal menus."""

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g136_bank as bank
import g136_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_data import thaw
from g128_train import features, logits, optimize, unpack
from g133_train import independent
from g134_target import target
from g134_train import compare, kl, same_build
from v8_collect import digest

OUT = Path("results/graph136-training.json")
START = play.folder(play.ARMS["guard"])
BATCH = 16
PHASES = {"final": 16, "a3": 48, "a2": 96, "a1": 96}


def origin():
    return {
        "actor": play.stamp("guard"),
        "files": {
            str(f): digest(Path(f))
            for f in (
                bank.mark("train"),
                START / "scratch.pt",
                "g136_train.py",
                "g136_play.py",
                "g136_bank.py",
                "g136_open.py",
                "GRAPH136_PLAN.md",
                "g134_train.py",
                "g134_target.py",
                "g129_objective.py",
                "g128_data.py",
                "g128_train.py",
                "g133_train.py",
                "g26_eval.py",
                "g26_train.py",
                "g26_model.py",
                "g76_train.py",
                "g74_model.py",
                "g69_policy.py",
                "results/graph129-training.json",
            )
        },
    }


def outcomes(values, boss):
    v = np.asarray(values, dtype=np.float64)
    b = np.asarray(boss, dtype=np.float64)
    if (
        v.ndim != 3
        or v.shape[0] != 4
        or v.shape[1] < 2
        or v.shape[-1] != 9
        or b.shape != (*v.shape[:2], 3)
        or not all(
            np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1.000001
            for x in (v, b)
        )
        or not np.isin(b[:, :, :2], [0, 1]).all()
        or not np.isin(v[:, :, 6], [0, 1]).all()
        or (b[:, :, 1] > b[:, :, 0]).any()
        or (b[:, :, 2] > b[:, :, 0]).any()
        or (v[:, :, 6] > b[:, :, 1]).any()
    ):
        raise ValueError("incomplete or contradictory boss outcomes")
    local = 0.35 * b[:, :, 1] + 0.20 * b[:, :, 2] + 0.20 * v[:, :, 4]
    return {
        "local": local,
        "full": local + 0.25 * v[:, :, 6],
        "win": v[:, :, 6],
        "boss": b[:, :, 1],
        "reached": b[:, :, 0],
        "quality": b[:, :, 2],
    }


def load(part, ref):
    index = json.loads(bank.mark(part).read_text())
    if index["source"] != bank.source(part):
        raise ValueError("collection changed")
    raw = []
    for job, sha in zip(bank.jobs(part), index["hashes"], strict=True):
        path = bank.path(job)
        if digest(path) != sha or job[2] in play.TEST:
            raise ValueError("wrong opening")
        rec = bank.read(path)
        if tuple(rec["job"]) != job:
            raise ValueError("wrong job")
        for m in rec["menus"]:
            x = thaw(m["row"])
            if (
                m["caps"]
                or not x["sample"]
                or x["dtype"] != {"draft": 10, "combat": 1}[m["role"]]
                or x["n_classes"] != len(m["values"][0])
                or m["act"] != {"a1": 1, "a2": 2, "a3": 3, "final": 3}[m["tag"]]
            ):
                raise ValueError("invalid menu")
            row = {
                "tag": m["tag"],
                "role": m["role"],
                "hero": job[1],
                "opening": job[2],
                "index": x["index"],
                **outcomes(m["values"], m["boss"]),
            }
            raw.append((row, x))
    return prepare(raw, ref)


def prepare(raw, ref):
    errors = Counter()
    data = []
    for role in ("draft", "combat"):
        rows = [v for v in raw if v[0]["role"] == role]
        for i in range(0, len(rows), BATCH):
            chunk = rows[i : i + BATCH]
            cases = features(ref, [x for t, x in chunk], role == "combat", errors)
            for (t, _), case in zip(chunk, cases, strict=True):
                t.update(case=case, p=case[-1].double().softmax(0).numpy())
                data.append(t)
    return data, errors


def scales(data):
    pools = defaultdict(list)
    for row in data:
        pools[row["role"]].append(row["full"].mean(0).var())
    return {k: max(0.02, float(np.sqrt(np.mean(v)))) for k, v in pools.items()}


def label(data, scale):
    for r in data:
        r["targets"] = {
            k: torch.tensor(target(r[k], r["p"], scale[r["role"]]), dtype=torch.float32)
            for k in ("full", "local")
        }


def plan(data):
    # Choose a stage, hero and opening before selecting a turn. All treatments
    # see exactly these examples, even when a final encounter has many turns.
    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, t in enumerate(data):
        pools[t["role"], t["tag"]][t["hero"]][t["opening"]].append(i)
    rng = Random(136123)
    order = []
    for tag, steps in PHASES.items():
        for _ in range(steps):
            batch = {}
            for role in ("draft", "combat"):
                avail = next(
                    (
                        pools[role, a]
                        for a in bank.ORDER[bank.ORDER.index(tag) :]
                        if pools[role, a]
                    ),
                    None,
                )
                if not avail:
                    raise ValueError("no earlier stage")
                heroes = sorted(avail)
                group = []
                for j in range(BATCH):
                    openings = avail[heroes[j % len(heroes)]]
                    group.append(rng.choice(openings[rng.choice(sorted(openings))]))
                batch[role] = group
            order.append(batch)
    permutation = list(range(len(order)))
    rng.shuffle(permutation)
    return order, permutation


def objective(net, group, actor, stats):
    combat = group[0]["role"] == "combat"
    args, old, pad = unpack([x["case"] for x in group])
    key = "local" if actor == "local" else "full"
    goal = pad_sequence([t["targets"][key] for t in group], batch_first=True)
    z = logits(net, *args, combat)
    if combat:
        offset = args[-1][..., 0] / 0.30
        prediction = z - 0.5 * offset if actor == "soft" else z
        supervised = kl(prediction, goal, pad).mean()
        anchor = kl(z - offset, independent(old, args[-1], pad), pad).mean()
        stats["combat"] += float(supervised.detach())
        stats["anchor"] += float(anchor.detach())
        (0.25 * (supervised + anchor)).backward()
    else:
        loss = kl(z, goal, pad).mean()
        stats["draft"] += float(loss.detach())
        (0.50 * loss).backward()


def fit(ref, data, trial=False):
    schedule, permutation = plan(data)
    nets = {k: deepcopy(ref) for k in play.NEW}
    opts = {k: optimize(net) for k, net in nets.items()}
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
                exposure[f"{role}/{x['tag']}/{x['hero']}"] += 1
        for k, m in nets.items():
            batch = schedule[permutation[step]] if k == "shuffle" else ordered
            opt = opts[k]
            opt.zero_grad(set_to_none=True)
            for role in ("draft", "combat"):
                objective(m, [data[j] for j in batch[role]], k, stats[k])
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 0.5, error_if_nonfinite=True
                )
            opt.step()
        if (step + 1) % 16 == 0:
            history.append(
                {k: {u: r / 16 for u, r in v.items()} for k, v in stats.items()}
            )
            print(step + 1, history[-1]["reverse"], flush=True)
    if not same_build(nets["reverse"], nets["soft"]):
        raise ValueError("unpaired towers")
    return nets, history, exposure


def run(mode):
    if mode not in ("fit", "reproduce", "smoke"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin()
    ref = read_net(START).requires_grad_(False)
    data, errors = load("train", ref)
    scale = scales(data)
    label(data, scale)
    nets, history, exposure = fit(ref, data, mode == "smoke")
    results = {}
    for k, net in nets.items():
        delta = compare(ref, net)
        if mode == "smoke":
            print(k, delta, errors)
            continue
        folder = play.folder(play.ARMS[k])
        if mode == "fit" and not folder.exists():
            checkpoint(net, folder)
        saved = read_net(folder)
        if not all(
            torch.equal(t, saved.state_dict()[n]) for n, t in net.state_dict().items()
        ):
            raise ValueError("different policy")
        results[k] = {
            "changed": delta,
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if mode == "smoke":
        return
    if src != origin():
        raise ValueError("source drift")
    doc = {
        "inputs": src,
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
        print("reproduced all four policies and training record")
    else:
        OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
