"""Paired difference in natural starts when only pretraining changes."""

import json
from pathlib import Path
from unittest.mock import patch

import torch

import g100_audit as audit
import g100_matched as control
from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g65_panel import paired
from g66_picks import counts
from g76_train import read_net
from g86_warm import folder, resume
from g90_train import BIN, PRE_BIN
from g91_report import COMMUNITY, describe
from g92_train import sources as comparison_sources
from g97_play import PARENT
from g98_report import extra
from g100_eval import file, read
from g100_init import ROOT, sources
from g100_matched import NAME
from g100_play import ARMS
from v8_collect import digest

OUTPUT = Path("results/graph100-stage.json")


def verify():
    _net, opt, pre = resume(True)
    meta = json.loads((ROOT / "complete.json").read_text())
    ref = json.loads((PARENT / "complete.json").read_text())
    rows = list(map(json.loads, (ROOT / "train.jsonl").read_text().splitlines()))
    if (
        len(rows) != 128
        or pre["weights"]["0"] != pre["weights"]["64"]
        or opt.state
        or meta["weights"]["0"] != ref["weights"]["0"]
        or meta["weights"]["64"] != pre["weights"]["64"]
        or meta["weights"]["64"] == ref["weights"]["64"]
        or meta["weights"]["128"] != identity(ROOT / "step128")
        or meta["log"] != digest(ROOT / "train.jsonl")
        or ref["log"] != digest(PARENT / "train.jsonl")
        or meta["actor"] != NAME
        or meta["sources"] != sources()
        or ref["sources"] != comparison_sources("practice")
        or meta["warm"] != digest(folder(True) / "complete.json")
        or any(meta[t] != ref[t] for t in ("plan", "runner", "pre_runner", "code"))
        or meta["runner"] != digest(BIN)
        or meta["pre_runner"] != digest(PRE_BIN)
        or rows[:64]
        != list(
            map(json.loads, (folder(True) / "train.jsonl").read_text().splitlines())
        )
        or any(r["steps"] for r in rows[:64])
        or any(
            r["step"] != j
            or not 0 <= r["maxerr"] <= 5e-4
            or (
                j > 64
                and (
                    r["reward"] != "(J+W)/2"
                    or not r["steps"]
                    or len(r["transfer"]["conditional"]) != 48
                )
            )
            for j, r in enumerate(rows, 1)
        )
    ):
        raise ValueError("stage swap was not controlled")
    return {
        "pre_steps": 0,
        "post_steps": sum(r["steps"] for r in rows[64:]),
        "maxerr": max(r["maxerr"] for r in rows),
        "history": digest(ROOT / "complete.json"),
        "reference": digest(PARENT / "complete.json"),
    }


def main():
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "train": verify(),
        "data": digest(file(NAME)),
        "reference": digest(file("practice")),
        "comparison": "practice minus warm_control",
    }
    with patch.multiple(
        audit,
        ARMS=ARMS | control.ARMS,
        actor=lambda _: read_net(ROOT / "step128"),
        settings=control.settings,
        stamp=control.stamp,
    ):
        out["audit"] = audit.validate(NAME)
    a, b = read("practice"), control.read()
    v = load_vocab()
    for h, names in json.loads(COMMUNITY.read_text())["community"].items():
        if h not in HEROES or [r["opening"] for r in a[h]] != [
            r["opening"] for r in b[h]
        ]:
            raise ValueError("unpaired test")
        x, y = [extra(r) for r in a[h]], [extra(r) for r in b[h]]
        out[h] = {
            "control": describe(b[h], y),
            "fields": [*names, "skip"],
            "counts": counts(b[h], list(names), v).sum(0).astype(int).tolist(),
            "paired": {
                k: paired([i[k] - j[k] for i, j in zip(x, y, strict=True)])
                for k in x[0]
            },
            "wins": [sum(r["won"] for r in z[h]) for z in (a, b)],
            "by_block": [
                [sum(r["act1"] for r in z[h][i : i + 250]) for z in (a, b)]
                for i in range(0, 1000, 250)
            ],
        }
    OUTPUT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
