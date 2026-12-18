"""Use one fixed menu panel to compare both ranking treatments to a common anchor."""

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from v8_fork import TEST, path
from v8_fork_replay import screens
from v8_model import pack, read_policy
from v8_train import chunks
from v9_collect import PARENT, ROLES, digest, weights
from v98_run import SOURCE
from v928_margins import contrast, summary
from v932_focus import save_once

OUT = Path("runs/v933")


@torch.no_grad()
def audit():
    actors = {
        "V8-B": PARENT,
        "source": SOURCE,
        **{f"V9.{i}": Path(f"runs/v9{i}/V9") for i in (31, 32, 33)},
    }
    models = {}
    for label, folder in actors.items():
        files = weights(folder)
        if label.startswith("V9."):
            meta = json.loads((folder / "summary.json").read_text())
            if meta["actors"] != list(map(digest, files)) or meta["source"] != list(
                map(digest, weights(SOURCE))
            ):
                raise ValueError("different source or parameters")
        models[label] = read_policy(files[0])[0].eval()
    report = {}
    for role in ROLES:
        cases = []
        for seed in TEST:
            f = path("fork", role, seed)
            with gzip.open(f) as file:
                cases.extend(screens(f.with_suffix(".screens.gz"), json.load(file)))
        logits = []
        for part in chunks(cases):
            batch = pack(part)
            z = {k: net.policy(batch).double().numpy() for k, net in models.items()}
            for i, row in enumerate(part):
                logits.append(
                    (
                        row["cls_kind"],
                        {k: v[i, : row["n_classes"]] for k, v in z.items()},
                    )
                )
        results = report[role] = {}
        for anchor in ("V8-B", "source", "V9.31", "V9.32"):
            result = results[anchor] = {}
            for name in ("V9.32", "V9.33"):
                if anchor == name:
                    continue
                pairs = []
                counts = Counter()
                for kinds, z in logits:
                    d = contrast(kinds, np.stack([z[anchor], z[name]]))
                    if d is not None:
                        pairs.append(d)
                    counts.update(
                        total=1, changed=int(z[anchor].argmax() != z[name].argmax())
                    )
                result[name] = dict(counts, **summary(pairs))
                if anchor in ("V8-B", "V9.32"):
                    filename = "menus-v8.json" if anchor == "V8-B" else "menus.json"
                    expected = json.loads((OUT / filename).read_text())[role][
                        "policies"
                    ][name]
                    if (
                        counts["changed"] != expected["changed"]
                        or counts["total"] != expected["menus"]
                    ):
                        raise ValueError("different fixed panel")
        results["overlap"] = Counter()
        for kinds, z in logits:
            a, b, c = (z[f"V9.{i}"].argmax() for i in (31, 32, 33))
            if a != b:
                results["overlap"]["previous_changes"] += 1
                results["overlap"][
                    "reverted" if c == a else "persisted" if c == b else "third_choice"
                ] += 1
            elif b != c:
                results["overlap"]["new_changes"] += 1
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    save_once(OUT / "reference.json", audit())
