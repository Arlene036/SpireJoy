"""Scoring agreement on withheld masked-search menus. Each decision gets equal weight."""

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g33_fixed import prob
from g39_model import Context
from g44_fixed import predict
from g47_fixed import policies
from g49_bank import STREAM, actor
from g49_train import delta
from g50_bank import digest_bytes
from g50_play import collect as prior
from g51_bank import CFG, ROOT
from g51_extra import TEMPS, install
from g51_infer import BIN
from g51_play import collect, policy
from g51_train import examples, fight_score
from v9_data import decode


def load(k):
    m = Context(True)
    m.load_state_dict(torch.load(ROOT / k / "scratch.pt", weights_only=True))
    return m.eval()


def verify():
    # Scrambling hidden state and scoring but declining probes must leave factual trajectories unchanged.
    checked = 0
    for h in HEROES:
        for s in range(142200000, 142200008):
            cmd, env = actor(h, s, "cal", "-", BIN)
            env["SPIRE_BLIND51"] = ",".join(map(str, (*CFG[:-1], 0)))
            obs = json.loads(subprocess.check_output(cmd, env=env))
            cold = collect("ref51", h, s, STREAM)[1]
            old = prior("ref50", h, s, STREAM)[1]
            if (
                not obs["probes51"]
                or digest_bytes(obs) != digest_bytes(old)
                or digest_bytes(obs) != digest_bytes(cold)
            ):
                raise ValueError("simulation changed the reference")
            checked += len(obs["probes51"])
    return checked


@torch.no_grad()
def audit():
    nets = {k: load(k) for k in ("free", "limited")}
    scores = defaultdict(lambda: defaultdict(Counter))
    rows = list(examples("panel", limit=False))
    for i in range(0, len(rows), 64):
        xs = rows[i : i + 64]
        b, e, z, _m = batch(xs)
        outputs = {
            "ref": z,
            **{k: fight_score(net(b, e), z, k) for k, net in nets.items()},
        }
        outputs.update({k: outputs["free"] / t for k, t in TEMPS.items()})
        for j, r in enumerate(xs):
            group = r["hero"] + ("_turn" if r["dtype"] == 1 else "_choice")
            pay = r["pay"]
            pots = np.isin(r["cls_kind"], [4, 5])
            for k, v in outputs.items():
                p = prob(v[j, : r["n_classes"]].double().numpy())
                a = p.argmax()
                scores[group][k].update(
                    n=1,
                    hit=int(a == r["a"]),
                    top_cost=float(pay.max() - pay[a]),
                    cost=float(pay.max() - p @ pay),
                    teacher_prob=float(p[r["a"]]),
                    pot=float(p[pots].sum()),
                    certain=int(p.max() >= 0.995),
                    entropy=float(-p @ np.log(p.clip(1e-100))),
                )
    return scores


@torch.no_grad()
def check(part):
    key = part + "51"
    net = load(part)
    by = defaultdict(list)
    with TemporaryDirectory() as tmp:
        for h in HEROES:
            for s in range(142200000, 142200006):
                path = Path(tmp) / "rows"
                res = collect(key, h, s, STREAM, save=path)
                if res != collect(key, h, s, STREAM):
                    raise ValueError("trace mismatch")
                edges = {a: e for a, _, _, _, e, _ in res[1]["kg"]}
                for r in decode(path):
                    if r["n_classes"] < 2:
                        continue
                    if r["dtype"] == 10:
                        r["edge"] = edges[r["index"]]
                        by["draft"].append(r)
                    elif r["is_combat"] and part != "limited":
                        by["turn" if r["dtype"] == 1 else "choice"].append(r)
    result = {}
    for label, rs in by.items():
        base = None
        if label == "draft":
            for r, z in zip(rs, predict(rs, policy(key)[1]), strict=True):
                r["baseline"] = z.astype(np.float32)
            base = policies(rs, ["rank47"])["rank47"]
        err = 0.0
        for i in range(0, len(rs), 48):
            block = rs[i : i + 48]
            b, e, _, _ = batch(block)
            pred = (
                (delta(net, b, e) if base is not None else net(b, e)).double().numpy()
            )
            for j, r in enumerate(block):
                v = pred[j, : r["n_classes"]]
                if base is not None:
                    v = v + base[i + j]
                diff = float(np.abs(v - r["logits"]).max())
                if not np.isfinite(diff) or diff > 0.0005:
                    raise ValueError((part, label, diff))
                err = max(diff, err)
        result[label] = [len(rs), err]
    return result


if __name__ == "__main__":
    install()
    torch.set_num_threads(1)
    result = {
        "passive": verify(),
        "parity": {k: check(k) for k in ["free", "limited", *TEMPS]},
    }
    print(result, flush=True)
    result["scores"] = audit()
    Path("results/graph51-audit.json").write_text(encode(result) + "\n")
