"""Counterfactual policy comparisons over identical reward menus and fixed follow-up actors."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g118_bank import BASE, FIELDS, REPS, jobs, rows
from g118_play import ARMS, folder, stamp
from g118_train import distribution, parity
from v8_collect import digest

KEYS = ("parent", "terminal", "upstream", "imitate", "joint", "off", "boost")
PAIRS = (
    ("terminal", "parent"),
    ("upstream", "parent"),
    ("upstream", "terminal"),
    ("joint", "imitate"),
    ("joint", "parent"),
    ("joint", "off"),
    ("boost", "joint"),
)
OUTPUT = Path("results/graph118-effects.json")


def signal(arms, outcomes):
    """Average independent follow-up streams within each opening before resampling."""
    expected = outcomes.mean(0)
    if (
        outcomes.shape != (REPS, len(arms["parent"]), len(FIELDS))
        or not np.isfinite(expected).all()
        or any(
            p.shape != arms["parent"].shape
            or not np.isclose(p.sum(), 1)
            or (p < 0).any()
            for p in arms.values()
        )
    ):
        raise ValueError("invalid probabilities or samples")
    return {
        a + "-" + b: {
            **dict(zip(FIELDS, ((arms[a] - arms[b]) @ expected).tolist(), strict=True)),
            "flips": int(arms[a].argmax() != arms[b].argmax()),
            "tv": float(abs(arms[a] - arms[b]).sum() / 2),
        }
        for a, b in PAIRS
    }


def describe(group, estimates):
    d = [r["results"] for r in group]
    if not d or len({r["opening"] for r in group}) != len(group):
        raise ValueError("invalid opening set")
    samples = np.concatenate([x.reshape(-1, len(FIELDS)) for x in d])
    wins = FIELDS.index("won")
    summary = {
        "menus": len(group),
        "options": sum(len(x[0]) for x in d),
        "fresh": len(samples),
        "wins": int(samples[:, wins].sum()),
        "winning_menus": sum(int(x[:, :, wins].max() > 0) for x in d),
        "stop_offered": sum(int(18 in r["cls_kind"]) for r in group),
        "nonstandard": sum(int(set(r["cls_kind"]) - {17, 18} != set()) for r in group),
        "different": {
            k: sum(int(np.ptp(x[:, :, i].mean(0)) > 1e-6) for x in d)
            for i, k in enumerate(FIELDS)
        },
    }
    if estimates:
        for a in estimates[0]:
            summary[a] = {
                k: paired([e[a][k] for e in estimates]) for k in estimates[0][a]
            }
    return summary


@torch.no_grad()
def test(part):
    data = list(rows(part))
    groups = [data[i : i + 32] for i in range(0, len(data), 32)]
    out = {}
    actors = {}
    for k in KEYS:
        a = ARMS[k]
        net = read_net(folder(a)).eval()
        net.edges.mul_(a.graph)
        if k == "parent":
            out["max_error"] = parity(net, data)
        probs = []
        for group in groups:
            logp, m, _, _ = distribution(net, group)
            probs.extend(
                [
                    p[valid].double().exp().numpy()
                    for p, valid in zip(logp, m, strict=True)
                ]
            )
        actors[k] = probs
    evidence = []
    for i, r in enumerate(data):
        p = {k: v[i] for k, v in actors.items()}
        if not np.allclose(p["parent"], r["ps"][1], atol=2e-5):
            raise ValueError("wrong behavior")
        no = r["cls_kind"] != 17
        if any(
            not np.allclose(p[k][no], p["joint"][no], atol=1e-6)
            for k in ("off", "boost")
        ):
            raise ValueError("graph changed non-card actions")
        evidence.append(signal(p, r["results"]))
    for h in HEROES:
        out[h] = {}
        for a in (1, 2):
            keys = [
                i for i, r in enumerate(data) if r["hero"] == h and r["act118"] == a
            ]
            out[h][str(a)] = describe(
                [data[i] for i in keys], [evidence[i] for i in keys]
            )
    return out


def counts(part):
    ledger = json.loads((BASE / part / "complete.json").read_text())
    out = {}
    valid = list(rows(part))
    for h in HEROES:
        for act in (1, 2):
            tags = [
                v
                for t, v in zip(jobs(part), ledger["files"], strict=True)
                if t[0] == h and t[2] == act
            ]
            d = describe(
                [r for r in valid if r["hero"] == h and r["act118"] == act], []
            )
            if d["menus"] != len(tags) - tags.count("none") - tags.count("cap"):
                raise ValueError("missing draft")
            out[f"{h}/{act}"] = {
                **d,
                "starts": len(tags),
                "none": tags.count("none"),
                "cap": tags.count("cap"),
            }
    return out


def binding():
    return {
        "source": digest(Path(__file__)),
        "actors": {k: stamp(k)["source"] for k in KEYS},
        "ledgers": {k: digest(BASE / k / "complete.json") for k in ("train", "hold")},
        "fields": list(FIELDS),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = binding()
    for part in ("hold", "train"):
        out[part] = test(part)
        print(part, out[part]["max_error"], flush=True)
    if sys.argv[1:]:
        if json.loads(OUTPUT.read_text()) != out:
            raise ValueError("changed scores")
    else:
        OUTPUT.write_text(encode(out) + "\n")
