"""Offline auxiliary experiment. No PPO updates, no reward changes, no action pruning."""

import json
from collections import Counter

import numpy as np
import torch
from torch import nn

from collect_effects import DATA, ROLES, SEEDS
from effect_rules import compile_rules, frozen_inputs, load_vocab

EVENTS = (
    "block_up",
    "energy_up",
    "hp_down",
    "hand_not_smaller",
    "shiv_up",
    "exhaust_up",
    "enemy_hp_down",
    "discard_up",
)


class EffectEncoder(nn.Module):
    """Encode clauses separately so effects on different triggers remain bound."""

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", torch.from_numpy(table), persistent=False)
        self.clause = nn.Sequential(
            nn.Linear(table.shape[-1], 48, bias=False),
            nn.SiLU(),
            nn.Linear(48, 32, bias=False),
        )

    def forward(self, ids, up):
        clauses = self.table[ids.long(), up.long()]
        return self.clause(clauses).sum(-2)


class EffectResidual(nn.Module):
    """Zero effect on existing 256d tokens at init. Expects public entity ids per token."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.projection = nn.Linear(32, 256, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, hidden, ids, up):
        return hidden + self.projection(self.encoder(ids, up))


class Probe(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.encoder = EffectEncoder(table)
        self.head = nn.Sequential(
            nn.Linear(256 + 48 + 10 + 32, 96), nn.SiLU(), nn.Linear(96, len(EVENTS))
        )

    def forward(self, x, ids, up):
        return self.head(torch.cat([x, self.encoder(ids, up)], -1))


def outcome(before, after):
    return [
        a > b if i not in (2, 3, 6) else (a >= b if i == 3 else a < b)
        for i, (b, a) in enumerate(zip(before, after, strict=True))
    ]


def samples():
    v = load_vocab()
    features = []
    ids = []
    labels = []
    up = []
    seeds = []
    stats = Counter()
    for s in SEEDS:
        for c in ROLES:
            rows = (DATA / f"{c}-{s}.jsonl").read_text().splitlines()
            end = json.loads(rows[-1])
            assert (
                end["role"] == c
                and int(end["seed"]) == s
                and end["outcome"] in ("won", "lost")
            )
            for line in rows[:-1]:
                row = json.loads(line)
                for p in row["plays"]:
                    if p["after"] is None:
                        stats["unobserved"] += 1
                        continue
                    if p["subchoices"]:
                        stats["resolved_subset"] += 1
                    k = p["id"]
                    assert v[k] == ("card", p["card"])
                    ids.append(k)
                    up.append(p["up"])
                    seeds.append(s)
                    features.append([*row["before"], p["cost"], int(p["up"])])
                    labels.append(outcome(row["before"], p["after"]))
                    stats["actual" if p["played"] else "alternative"] += 1
    return (
        np.array(ids),
        np.array(up, dtype=np.int64),
        np.array(features, dtype=np.float32),
        np.array(labels, dtype=np.float32),
        np.array(seeds),
        dict(stats),
    )


def fit(x, y, ids, up, train, test, table, init):
    torch.manual_seed(init)
    model = Probe(table)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.BCEWithLogitsLoss()
    idx = torch.from_numpy(np.flatnonzero(train))
    for _ in range(6):
        for i in idx[torch.randperm(len(idx))].split(512):
            loss = loss_fn(model(x[i], ids[i], up[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        ix = torch.from_numpy(np.flatnonzero(test))
        logits = model(x[ix], ids[ix], up[ix])
        brier = (logits.sigmoid() - y[ix]).square().mean(0)
        return {
            "bce": loss_fn(logits, y[ix]).item(),
            "brier": brier.mean().item(),
            "per_event": dict(zip(EVENTS, brier.tolist(), strict=True)),
        }, model.encoder.state_dict()


def run():
    torch.set_num_threads(2)
    build, emb, prior = frozen_inputs()
    table, columns = compile_rules(build, cross_version_probe=True)
    ids, up, obs, y, seeds, counts = samples()
    # Whole games stay together. Optionally withhold every fifth observed card ID
    # from probe training to test transfer beyond memorizing individual plays.
    train = np.isin(seeds, SEEDS[:12])
    test = ~train
    report = {
        "simulator": build,
        "source": json.loads((DATA / "calls.json").read_text())["build"],
        "counts": counts,
        "unique_cards": len(set(ids)),
        "targets": EVENTS,
        "experiments": {},
    }
    for fold in range(-1, 5):
        split = "new_seeds" if fold == -1 else f"new_seeds_unseen_actions_{fold}"
        tr, te = train, test
        if split != "new_seeds":
            held = np.isin(ids, np.unique(ids)[fold::5])
            tr = train & ~held
            te = test & held
        z = (obs - obs[tr].mean(0)) / obs[tr].std(0).clip(min=1)
        x = torch.from_numpy(np.concatenate([emb[ids], prior[ids], z], axis=-1))
        exp = {
            "train": int(tr.sum()),
            "test": int(te.sum()),
            "test_cards": len(set(ids[te])),
            "results": {},
        }
        for mode in ("original", "calls", "calls_rules"):
            features = table.copy()
            if mode == "original":
                features.fill(0)
            if mode == "calls":
                features[:, :, :, [not c.startswith("possible/") for c in columns]] = 0
            results = []
            for init in (73, 97, 111):
                m, encoder = fit(
                    x,
                    torch.from_numpy(y),
                    torch.from_numpy(ids),
                    torch.from_numpy(up),
                    tr,
                    te,
                    features,
                    init,
                )
                results.append(m)
                if split == "new_seeds" and mode == "calls_rules" and init == 73:
                    torch.save(
                        {
                            "encoder": encoder,
                            "columns": columns,
                            "offline_only": True,
                            "simulator": build,
                            "source": report["source"],
                        },
                        DATA / "auxiliary.pt",
                    )
            exp["results"][mode] = results
            print(
                split,
                mode,
                exp["train"],
                exp["test"],
                np.mean([m["bce"] for m in results]),
                np.mean([m["brier"] for m in results]),
                flush=True,
            )
        report["experiments"][split] = exp
    # Pool by number of held-out actions, not number of card types in each fold.
    folds = [v for k, v in report["experiments"].items() if k != "new_seeds"]
    assert sum(v["test"] for v in folds) == test.sum()
    report["unseen_pooled"] = {
        mode: {
            metric: float(
                np.average(
                    [np.mean([m[metric] for m in v["results"][mode]]) for v in folds],
                    weights=[v["test"] for v in folds],
                )
            )
            for metric in ("bce", "brier")
        }
        for mode in exp["results"]
    }
    print(report["unseen_pooled"])
    (DATA / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
