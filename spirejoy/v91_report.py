"""Public summaries of a fixed checkpoint. Never imported by the learner."""

import json
from collections import defaultdict
from shutil import copyfile

import numpy as np
import torch

from effect_rules import load_vocab
from v8_model import pack, read_policy
from v9_collect import PARENT, ROLES, read, weights
from v9_data import decode, pairs
from v9_diagnose import diagnostics, option_stats, save
from v91_audit import DEST, card, tables, write
from v91_collect import OUT, SOURCE, STARTS, history
from v91_run import MODEL


@torch.no_grad()
def uptake(nets, vocab):
    """Count a card once per menu. Keep forced trials apart from free choices."""
    grids = tables(OUT / "train")
    probes = int((OUT / "probe.complete").read_text())
    extra = {}
    for i in range(probes):
        extra.update(tables(OUT / f"probe-{i}"))
    prior = history()
    groups = defaultdict(list)
    for role in ROLES:
        for s in STARTS:
            path = OUT / "train" / f"{role}-{s}.gz"
            g = read(OUT / "census" / path.name)[0]
            opts = {i: o for _, _, o, _, i in g["picks"]}
            rows = [r for r in decode(path.with_suffix(".bin")) if r["index"] in opts]
            if len(rows) != len(opts):
                raise ValueError("incomplete natural menu replay")
            if not rows:
                continue
            batch = pack(rows)
            logits = {
                tag: nets[tag].policy(batch).double().numpy() for tag in ("V9", "V9.1")
            }
            for j, row in enumerate(rows):
                k = row["n_classes"]
                i = row["index"]
                z, new = (x[j, :k] for x in logits.values())
                if not np.allclose(z, row["logits"], atol=0.003):
                    raise ValueError("logged action distribution mismatch")
                key = role, s, i
                rank = pairs(grids[key][0], 0.8) if key in grids else []
                positions = defaultdict(list)
                for a, (kind, ident) in enumerate(opts[i]):
                    if kind == 17:
                        positions[ident].append(a)
                for ident, indices in positions.items():
                    a0, g0, _ = option_stats(z, indices)
                    a1, g1, _ = option_stats(new, indices)
                    label = (
                        "train"
                        if key in grids
                        else "probe"
                        if key in extra
                        else "other"
                    )
                    counts = [int(x in indices) - int(y in indices) for x, y in rank]
                    groups[role, ident, label].append(
                        (counts.count(1), counts.count(-1), a0, a1, g0, g1)
                    )
    for (role, ident, sample), obs in sorted(groups.items()):
        pos, neg, a0, a1, g0, g1 = np.asarray(obs).T
        yield {
            "role": role,
            "card": card(vocab, ident),
            "sample": sample,
            "prior_fork_menus": prior[role][ident],
            "offers": len(obs),
            "training_positive": int(pos.sum()),
            "training_negative": int(neg.sum()),
            "before_top": int(a0.sum()),
            "after_top": int(a1.sum()),
            "median_gap_before": float(np.median(g0)),
            "median_gap_after": float(np.median(g1)),
        }


def publish():
    if not (OUT / "evaluated").exists():
        raise ValueError("run the fixed evaluation first")
    table = {"V8-B": PARENT, "V9": SOURCE, "V9.1": MODEL}
    nets = {k: read_policy(weights(d)[0])[0] for k, d in table.items()}
    vocab = load_vocab()
    save("v91-margins.csv", [row for r in ROLES for row in diagnostics(r, vocab, nets)])
    save("v91-uptake.csv", list(uptake(nets, vocab)))
    for f in [
        "paired.csv",
        "paired.json",
        "menus.json",
        "menus-v8.json",
        "schedule.json",
    ]:
        copyfile(OUT / f, DEST / ("v91-" + f))
    write("training", json.loads((MODEL / "summary.json").read_text()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    publish()
