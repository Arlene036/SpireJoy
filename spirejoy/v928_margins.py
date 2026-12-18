"""Frozen-menu diagnostic for a broad shift in skip vs best-card scores."""

import gzip
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from v9_collect import ROLES, weights


def contrast(kinds, logits):
    kinds = np.asarray(kinds)
    cards, skips = kinds == 17, kinds == 18
    if logits.shape != (2, len(kinds)) or not np.isfinite(logits).all():
        raise ValueError("unexpected paired logits")
    if not cards.any() or skips.sum() != 1 or not (cards | skips).all():
        return None
    delta = logits[:, skips].ravel() - logits[:, cards].max(axis=1)
    return (*delta, *skips[logits.argmax(axis=1)])


def summary(pairs):
    old, new, was, now = np.asarray(pairs).T
    shift = new - old
    return {
        "menus": len(pairs),
        "increased": int((shift > 0).sum()),
        "decreased": int((shift < 0).sum()),
        "median_delta": float(np.median(shift)),
        "q25": float(np.quantile(shift, 0.25)),
        "q75": float(np.quantile(shift, 0.75)),
        "to_skip": int((was < now).sum()),
        "to_card": int((was > now).sum()),
    }


def run(prev, out, name):
    import torch

    from v8_fork import TEST, path
    from v8_fork_replay import screens
    from v8_model import pack, read_policy
    from v8_train import chunks

    torch.set_num_threads(1)
    ref = json.loads((out / "menus.json").read_text())
    nets = [read_policy(weights(p / "V9")[0])[0].eval() for p in (prev, out)]
    report = {}
    with torch.no_grad():
        for role in ROLES:
            rows = []
            for seed in TEST:
                f = path("fork", role, seed)
                with gzip.open(f) as h:
                    rows.extend(screens(f.with_suffix(".screens.gz"), json.load(h)))
            groups = defaultdict(list)
            changed = 0
            for part in chunks(rows):
                b = pack(part)
                z = torch.stack([net.policy(b) for net in nets]).double().numpy()
                for j, r in enumerate(part):
                    pair = z[:, j, : r["n_classes"]]
                    changed += int(pair[0].argmax() != pair[1].argmax())
                    x = contrast(r["cls_kind"], pair)
                    if x is not None:
                        groups["overall"].append(x)
                        groups[str(r["act"])].append(x)
            expected = ref[role]["policies"][name]
            if len(rows) != expected["menus"] or changed != expected["changed"]:
                raise ValueError("unmatched fixed menus")
            report[role] = {
                "total": len(rows),
                "changed": changed,
                "eligible": {k: summary(v) for k, v in groups.items()},
            }
    return report


if __name__ == "__main__":
    from v921_run import write

    parser = ArgumentParser()
    parser.add_argument(
        "--trial",
        choices=("28", "29", "30", "31", "32", "33", "34", "35"),
        default="28",
    )
    version = parser.parse_args().trial
    before = Path("runs/v9" + ("29" if version == "31" else str(int(version) - 1)))
    after = Path("runs/v9" + version)
    write(after / "margins.json", run(before, after, "V9." + version))
