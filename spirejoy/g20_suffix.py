"""Post-fit checks on training representations and on changed evaluation choices."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from g6_run import graph
from g10_pairs import first_change
from g17_towers import compare
from g18_typed import vocabulary
from g19_follow import chain
from g19_run import read
from g20_run import ACTORS, EXTRA, FOLDER, ROLES, relation, write


def follow():
    catalog = graph()
    vocab = vocabulary(catalog)
    out = {}
    for h in ROLES:
        rows = out[h] = {k: Counter() for k in ("guide", "off")}
        for seed in EXTRA:
            a, b = (read(FOLDER / k / f"{h}-{seed}.gz")[0] for k in rows)
            j = first_change(a, b)
            if j is None:
                continue
            for k, g in zip(rows, (a, b), strict=True):
                rows[k].update(chain(g, j, catalog, vocab))
        print(
            h,
            [
                (k, c["switched"], c["linked"], c["paid"], c["repeat"])
                for k, c in rows.items()
            ],
        )
    write(Path("results/graph20-follow.json"), out)


def audit():
    import torch

    import g17_towers
    import g20_aux as aux
    from g7_probe import network
    from g20_fit import ROOT, model, prev, validated

    torch.set_num_threads(2)
    with patch.multiple(g17_towers, ACTORS=ACTORS, validated=relation):
        comparisons = {k: compare("guide", k) for k in ("standard", "plain", "shuffle")}
    path = ROOT / model("typed")
    net, _ = network(model("typed"))
    spec = validated("typed")
    state = torch.load(path / "joint.pt", map_location="cpu", weights_only=True)
    head = aux.head()
    head.load_state_dict(
        torch.load(path / "decoder.pt", map_location="cpu", weights_only=True)
    )
    samples = aux.chunks(aux.structure(aux.TRAINING), "typed")
    total = aux.counts(samples)
    stats = []
    # Keep the decoder and final weights fixed. No policy is tuned on this sweep.
    with torch.no_grad():
        for early, late in [
            (0, 0),
            (0, 1),
            (1, 0),
            (0.0625, 1),
            (0.25, 1),
            (0.5, 1),
            (1, 1),
        ]:
            hits = n = 0
            event = kind = 0
            for b, p, _ in samples:
                r = prev.prepare(
                    net,
                    b,
                    state["adapter"] * late,
                    state["gate"],
                    spec["scale"],
                    state["edge"],
                    spec["gain"] * early,
                    state["mixer"],
                    spec["lambda"],
                )
                z = head(*aux.features(net, r, p))
                a, c = aux.objective(z, p, total)
                event += float(a)
                kind += float(c)
                target = p["role"]
                active = target[:, :, -1] == 0
                ok = target.gather(-1, z[1].argmax(-1, keepdim=True)).squeeze(-1) > 0
                hits += int((ok & active).sum())
                n += int(active.sum())
            stats.append(
                {
                    "early": float(early),
                    "late": float(late),
                    "event": event,
                    "role": kind,
                    "active_hits": hits,
                    "active": n,
                }
            )
            print(early, late, round(event, 5), round(kind, 4), hits, n, flush=True)
    write(
        Path("results/graph20-towers.json"),
        {"compared_with_typed": comparisons, "training_only": stats},
    )


if __name__ == "__main__":
    if "--train" in sys.argv:
        audit()
    else:
        follow()
