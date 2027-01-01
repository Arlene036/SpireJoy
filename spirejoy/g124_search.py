"""Isolate inference search from policy change on the same archived boss menus."""

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch

import g122_transfer as bank
import g124_play as suite
from g26_eval import HEROES, encode
from g53_audit import infer
from g76_train import read_net
from g124_entries import load
from v8_collect import digest

OUT = Path("results/graph124-search.json")
KEYS = ("parent", "standard", "combat_only", "historical")


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    items = list(bank.read())
    seen = {r["opening"] for p in ("train", "hold") for r in load(p)}
    if seen.intersection(t["opening"] for t, _, _, _ in items):
        raise ValueError("overlap")
    rows = [r for t, pos, r, s in items]
    logits = {}
    weights = {}
    for k in KEYS:
        mod, actor = (bank.historical, "joint") if k == "historical" else (suite, k)
        folder = mod.folder(mod.ARMS[actor])
        weights[k] = digest(folder / "scratch.pt")
        logits[k] = infer(read_net(folder), rows, "off")
    groups = defaultdict(list)
    with patch.multiple(bank, suite=suite, ARMS=KEYS):
        for i, (t, pos, r, s) in enumerate(items):
            g = r["results"][:, :, bank.FIELDS.index("clear")].mean(0)
            ps = {k: bank.row(z[i], s, r, k) for k, z in logits.items()}
            bare = {k: bank.soft(z[i] / 0.30) for k, z in logits.items()}
            warm = {k: bank.soft(z[i]) for k, z in logits.items()}
            for method, p in (("search", ps), ("raw", bare), ("raw_T1", warm)):
                groups[t["hero"], method].append((t["opening"], p, g))
        out = {
            h: {m: bank.measure(groups[h, m]) for m in ("search", "raw", "raw_T1")}
            for h in HEROES
        }
    return {
        "groups": out,
        "code": digest(Path(__file__)),
        "models": weights,
        "bank": digest(bank.MARK),
    }


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
