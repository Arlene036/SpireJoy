"""Measure retained draft changes with the inference graph switched off."""

import json

import torch

from g26_eval import HEROES, identity
from g26_model import Scratch
from g27_graph import COEFS
from g37_fixed import summarize
from g38_design import OUT, PRE, STEPS
from g38_fixed import readout
from g38_intervention import LIMIT, protocol
from g38_measure import compare, projection
from g38_menus import lock
from g38_report import save
from g38_train import hashes


def load(scale):
    root = OUT / ("rank" if scale == 1 else f"factor{scale}")
    params = json.loads((root / "protocol.json").read_text())
    expected = (
        protocol(scale)
        if scale != 1
        else {"start": identity(PRE), "source": hashes(), "steps": STEPS, "arm": "rank"}
    )
    if params != expected:
        raise ValueError("wrong training inputs")
    folder = root / f"step{LIMIT}"
    actual = identity(folder)
    logs = (root / "history.jsonl").read_text().splitlines()
    if scale != 1 and (
        len(logs) != LIMIT or json.loads((root / "complete.json").read_text()) != actual
    ):
        raise ValueError("incomplete intervention")
    if len(logs) < LIMIT:
        raise ValueError("missing log")
    errors = []
    wins = 0
    updates = 0
    for step, x in enumerate(logs[:LIMIT], 1):
        row = json.loads(x)
        metrics = row.get("counts", row)
        if (
            row.get("step", row.get("batch")) != step
            or metrics["temp"] != 3
            or metrics["error"] > 5e-4
            or row["start"]["edges"] != actual["edges"]
        ):
            raise ValueError("replay failed")
        if step == 1 and any(
            row["start"][k] != params["start"][k] for k in ("build", "combat")
        ):
            raise ValueError("different starting weights")
        errors.append(metrics["error"])
        updates += metrics["steps"]
        wins += (
            row["wins"] if scale != 1 else sum(v["won"] for v in row["cells"].values())
        )
    net = Scratch()
    net.load_state_dict(
        torch.load(folder / "scratch.pt", weights_only=True, map_location="cpu")
    )
    field = torch.tensor(COEFS["strong"])
    if not torch.equal(net.edges, scale * field):
        raise ValueError("wrong graph vector")
    # All readouts use the same basis. In particular, raw scores exclude the graph.
    with torch.no_grad():
        net.edges.copy_(field)
    return net.eval(), {
        "model": actual,
        "maxerr": max(errors),
        "steps": updates,
        "wins": wins,
    }


def card_scores(menus, records):
    """Remove skip and renormalize the raw policy before measuring projection."""
    result = []
    for m, z in zip(menus, records, strict=True):
        keep = [i for i, (kind, _) in enumerate(m["opts"]) if kind == 17]
        if len(keep) < 2:
            continue
        r = {k: z[0][k][keep] for k in ("p", "raw", "edge")}
        r["p"] = r["p"] / r["p"].sum()
        result.append({0: r})
    return result


def main():
    torch.set_num_threads(1)
    panel = json.loads((OUT / "panel.json").read_text())
    signature = lock()
    if any(panel[k] != v for k, v in signature.items()):
        raise ValueError("wrong menu panel")
    out = {"inputs": signature, "models": {}, "batches": LIMIT}
    reports = {h: {} for h in HEROES}
    for scale in (0, 1, 4):
        model, meta = load(scale)
        out["models"][str(scale)] = meta
        for h in HEROES:
            reports[h][scale] = readout(model, panel[h], False)
    for h, rows in reports.items():
        diffs = {str(k): compare(rows[k], rows[0]) for k in (1, 4)}
        subset = {
            scale: card_scores(panel[h], records) for scale, records in rows.items()
        }
        for k in (1, 4):
            diffs[str(k)]["without_skip"] = projection(subset[k], subset[0])
        out[h] = {
            "menus": len(panel[h]),
            "vs_disabled": diffs,
            "readouts": {str(k): summarize(v) for k, v in rows.items()},
        }
        print(h, diffs)
    save("-graph", out)


if __name__ == "__main__":
    main()
