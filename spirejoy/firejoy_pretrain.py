"""Self-supervised pretraining on simulator events only. No preference or policy loss."""

import argparse
import gzip
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from v9_social_events import audit_turns

FIELDS = (
    "extra_draw",
    "discard",
    "exhaust",
    "generated",
    "energy_in",
    "energy_spent",
    "automatic",
    "discard_auto",
    "repeated_instance",
    "damage",
    "blocked",
)
AMOUNTS = {"gain": "energy_in", "spend": "energy_spent", "incoming": "blocked"}
N = len(FIELDS)
ROLES = ("Ironclad", "Silent")
WIDTH = 48
HORIZON = 64


def summarize_fight(boss):
    """Use positive event rounds, including terminal effects after the final decision."""
    events = boss["events"]
    audit_turns(events)
    rows = {}
    prior_plays = set()
    discarded = set()
    for _, (t, _, _, e) in events:
        if t <= 0:
            continue
        if t not in rows:
            if t != len(rows) + 1:
                raise ValueError("Non-contiguous rounds")
            rows[t] = Counter()
            discarded.clear()
        row = rows[t]
        tag = e[0]
        if tag in {"gen", "draw", "burn"}:
            discarded.discard(e[1])
            if tag == "draw":
                row["extra_draw"] += int(not e[3])
            elif tag == "burn":
                row["exhaust"] += 1
            else:
                row["generated"] += int(e[4])
        elif tag == "discard":
            discarded.add(e[1])
            row["discard"] += 1
        elif tag == "play":
            row["automatic"] += int(e[3])
            row["discard_auto"] += int(e[3] and e[1] in discarded)
            row["repeated_instance"] += int(e[1] in prior_plays)
            prior_plays.add(e[1])
            discarded.discard(e[1])
        elif tag == "hit" and e[4]:
            row["damage"] += max(0, e[2] - max(e[3], 0))
        elif tag in AMOUNTS:
            row[AMOUNTS[tag]] += max(0, e[1])
    if not 0 < len(rows) <= HORIZON:
        raise ValueError("Invalid fight length")
    return torch.tensor(
        [[r[key] for key in FIELDS] for r in rows.values()], dtype=torch.float32
    )


def partition(starts, seed=42):
    if len(set(starts)) != len(starts) or len(starts) < 10:
        raise ValueError("Expected at least ten distinct parent starts")
    order = np.random.default_rng(seed).permutation(starts).tolist()
    n = len(order) // 5
    return {"train": order[2 * n :], "dev": order[n : 2 * n], "test": order[:n]}


def load_data(folder):
    meta = json.loads((folder / "config.json").read_bytes())
    if len(meta) != 5 or meta[0] != "cal":
        raise ValueError("Only independent calibration data are accepted")
    groups = partition(meta[-1])
    sets, stats = {}, {}
    digest = hashlib.sha256()
    for split, starts in groups.items():
        sets[split] = []
        counts = Counter()
        for start in starts:
            for role in ROLES:
                p = folder / f"{role}-{start}.gz"
                raw = gzip.decompress(p.read_bytes())
                digest.update(p.name.encode() + b"\0" + raw)
                game = json.loads(raw)
                counts["games"] += 1
                for boss in game["bosses"].values():
                    x = summarize_fight(boss)
                    counts["fights"] += 1
                    counts["turns"] += len(x)
                    counts["past_last_decision"] += int(len(x) > boss["turns"])
                    if len(x) > 1:
                        sets[split].append((role, x))
                        counts["transitions"] += len(x) - 1
        stats[split] = dict(counts)
    return sets, stats, {"sha256": digest.hexdigest(), "sim_and_policy": meta[1:4]}


class Encoder(nn.Module):
    """Causal turn representations. The linear forecasting head is disposable."""

    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.project = nn.Linear(N, WIDTH)
        self.position = nn.Embedding(HORIZON, WIDTH)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    WIDTH,
                    4,
                    96,
                    dropout=0.05,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(WIDTH)
        self.predict = nn.Linear(WIDTH, N)

    def normalize(self, x):
        return (x.log1p() - self.mean) / self.scale

    def encode(self, x):
        t = x.shape[1]
        h = self.project(self.normalize(x)) + self.position(
            torch.arange(t, device=x.device)
        )
        mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        for block in self.blocks:
            h = block(h, src_mask=mask)
        return self.norm(h)

    def forward(self, x):
        return self.predict(self.encode(x))


def batch(samples):
    lengths = torch.tensor([len(x) - 1 for _, x in samples])
    raw = nn.utils.rnn.pad_sequence([x for _, x in samples], batch_first=True)
    # Padding is strictly to the right, so causal attention never reads it at a valid step.
    valid = torch.arange(raw.shape[1] - 1)[None, :] < lengths[:, None]
    return raw[:, :-1], raw[:, 1:][valid], valid


def linear_inputs(x, mask):
    """Ridge control uses the current turn, causal prefix mean and turn number."""
    t = torch.arange(1, x.shape[1] + 1, dtype=x.dtype)[None, :, None].expand(
        *x.shape[:2], 1
    )
    return torch.cat([x, x.cumsum(1) / t, t.log(), torch.ones_like(t)], -1)[
        mask
    ].double()


@torch.no_grad()
def evaluate(model, samples, constant, ridge):
    model.eval()
    x, y, valid = batch(samples)
    target = model.normalize(y)
    pred = model(x)[valid]
    base = linear_inputs(model.normalize(x), valid) @ ridge
    err = (pred - target).square()
    control = (base - target).square()
    return {
        "transitions": len(y),
        "mean_mse": float((constant - target).square().mean()),
        "ridge_mse": float(control.mean()),
        "ridge_by_field": dict(zip(FIELDS, control.mean(0).tolist(), strict=True)),
        "transformer_mse": float(err.mean()),
        "mse_by_field": dict(zip(FIELDS, err.mean(0).tolist(), strict=True)),
    }


def restore(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["task"] != "next_turn" or tuple(state["fields"]) != FIELDS:
        raise ValueError("Wrong checkpoint type")
    weights = state["model"]
    model = Encoder(weights["mean"], weights["scale"])
    model.load_state_dict(weights)
    return model.eval()


def run(data, output, epochs=25):
    if epochs < 1:
        raise ValueError("Expected at least one epoch")
    start = time.monotonic()
    sets, stats, source = load_data(data)
    train = sets["train"]
    torch.manual_seed(42)
    if any({role for role, _ in part} != set(ROLES) for part in sets.values()):
        raise ValueError("Missing character or empty split")
    obs = torch.cat([x for _, x in train]).log1p()
    model = Encoder(obs.mean(0), obs.std(0).clamp_min(0.1))
    x, y, mask = batch(train)
    a = linear_inputs(model.normalize(x), mask)
    b = model.normalize(y).double()
    constant = b.mean(0)
    ridge = torch.linalg.solve(a.T @ a + torch.eye(a.shape[1], dtype=a.dtype), a.T @ b)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "turn_encoder.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    chosen = None
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(train)).split(32):
            x, y, mask = batch([train[int(i)] for i in ids])
            opt.zero_grad(set_to_none=True)
            loss = (model(x)[mask] - model.normalize(y)).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        dev = evaluate(model, sets["dev"], constant, ridge)["transformer_mse"]
        history.append(dev)
        if dev < best:
            best, chosen = dev, epoch
            torch.save(
                {
                    "task": "next_turn",
                    "fields": FIELDS,
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "source": source,
                },
                target,
            )
        if epoch == 1 or epoch % 5 == 0:
            print("epoch", epoch, "dev MSE", round(dev, 5), flush=True)
    if chosen is None:
        raise ValueError("No finite validation score")
    model = restore(target)
    test = sets["test"]
    scores = {
        role: evaluate(model, [(r, x) for r, x in test if r == role], constant, ridge)
        for role in ROLES
    }
    scores["pooled"] = evaluate(model, test, constant, ridge)
    report = {
        "task": "next_turn",
        "source": source,
        "parameters": sum(x.numel() for x in model.parameters()),
        "split_counts": stats,
        "best_epoch": chosen,
        "dev_mse": history,
        "held_out": scores,
        "cpu_threads": torch.get_num_threads(),
        "seconds": time.monotonic() - start,
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(stats, scores["pooled"], "seconds", report["seconds"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("runs/firejoy2/cal"))
    p.add_argument("--output", type=Path, default=Path("runs/firejoy2/pretrain"))
    p.add_argument("--epochs", type=int, default=25)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.output, args.epochs)
