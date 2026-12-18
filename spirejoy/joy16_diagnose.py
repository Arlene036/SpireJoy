"""Post-fit support audit on all fork menus. No audit data is read by the trainer."""

from collections import Counter, defaultdict

import numpy as np

import joy14_rewards
from effect_rules import load_vocab
from joy16_eval import actors
from joy16_rewards import ROOT, load
from junction_data import menu, write
from mesh_fit import comparisons
from relay_cache import model_for, paths
from v9_collect import digest, read

LABELS = ("binary", "joy14", "joy16")


def policies(records):
    import torch

    from loom_batches import collate
    from loom_net import forward

    torch.set_num_threads(2)
    model = model_for("binary")
    batch = collate([menu(r) for r in records], None)
    scores = {}
    with torch.no_grad():
        original = forward(model, batch)[0]
        if not torch.allclose(original, batch["z"], atol=1e-4):
            raise ValueError("different parent")
        scores["parent"] = (original * batch["temp"][:, None]).numpy()
        versions = {}
        for label in LABELS:
            files = actors(label)
            versions[label] = digest(files[-1])
            obj = torch.load(
                files[-1].parent / "joint.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(obj["model"])
            z = forward(model, batch)[0]
            scores[label] = (z * batch["temp"][:, None]).numpy()
    return scores, versions


def describe():
    training = load()
    rows = list(comparisons(training))
    prev = list(comparisons(joy14_rewards.load()))
    scores, weights = policies([row for row, _, _ in rows])
    vocab = load_vocab()
    effects = defaultdict(lambda: defaultdict(Counter))
    shifts = defaultdict(Counter)
    for t, ((r, y, _), (r0, y0, _)) in enumerate(zip(rows, prev, strict=True)):
        h, s = r["key"].split("-")
        if r != r0 or not np.array_equal(y[:, :, 0], y0[:, :, 0]):
            raise ValueError("menu mismatch")
        path = paths("binary", h, int(s))[0][0]
        (game,) = read(path)
        ((_, _, opts, _, _),) = [p for p in game["picks"] if p[4] == r["idx"]]
        if [k for k, _ in opts] != [17, 17, 17, 18]:
            raise ValueError("unexpected menu")
        names = [
            vocab[i][1].removesuffix("_CARD") if k == 17 else "_SKIP" for k, i in opts
        ]
        top = {k: int(z[t].argmax()) for k, z in scores.items()}
        means = y[:, :, 1].mean(0)
        best = means == means.max()
        d = shifts[h]
        d.update(
            menus=1,
            unique=int(sum(best) == 1),
            different=int(top["binary"] != top["joy16"]),
            changed=int(top["parent"] != top["joy16"]),
            revised=int(top["joy14"] != top["joy16"]),
        )
        if sum(best) == 1:
            d.update({k: int(best[v]) for k, v in top.items()})
            if not best[top["parent"]]:
                d.update(disagree=1, fixed=int(best[top["joy16"]]))
        for j, name in enumerate(names):
            q = effects[h][name]
            q.update(
                offers=1,
                streams=len(y),
                wins=int(y[:, j, 0].sum()),
                paid=float(y[:, j, 1].sum()),
                prior=float(y0[:, j, 1].sum()),
                sole_best=int(sum(best) == 1 and best[j]),
            )
            q.update({k: int(j == v) for k, v in top.items()})
            for k, z in scores.items():
                q["margin_" + k] += float(z[t, j] - np.delete(z[t], j).max())
            if j != 3:
                q.update(
                    skip_wins=int(y[:, 3, 0].sum()),
                    skip_paid=float(y[:, 3, 1].sum()),
                    skip_prior=float(y0[:, 3, 1].sum()),
                    beats_skip=int(means[j] > means[3]),
                    both_win=int((y[:, [j, 3], 0].sum(1) == 2).sum()),
                )
    if (
        sum(v["menus"] for v in shifts.values()) != 160
        or sum(q["streams"] for cards in effects.values() for q in cards.values())
        != 2208
    ):
        raise ValueError("wrong branch counts")
    return {"weights": weights, "summary": shifts, "options": effects}


if __name__ == "__main__":
    result = describe()
    print(result["summary"])
    write(ROOT / "forks.json", result)
