"""Off-policy one-menu audit. No rollout labels flow into the policy."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import Scratch, batch
from g27_graph import COEFS
from g33_fixed import interval, prob
from g34_credit import best, identify
from g34_design import ARMS, OUT, PRE, STEPS
from g34_menus import FIXED, lock, read_row

COLUMNS = ("bridge", "horizon", "joy", "act1", "act2", "won", "floor")


def transfer(values):
    picks = np.argmax(values[:3].mean(0)[:, :2], axis=0)
    for j, i in enumerate(picks):
        if best(values[:3, :, j].mean(0)) is None:
            return None
    return values[3:].mean(0)[picks[1]] - values[3:].mean(0)[picks[0]], bool(
        picks[0] != picks[1]
    )


def differences(vec):
    if not vec:
        return {"n": 0}
    return {
        "n": len(vec),
        **{label: interval([row[j] for row in vec]) for j, label in enumerate(COLUMNS)},
    }


def compare(entries):
    rare = {t: [] for t in ("single", "confirm")}
    direct = []
    changed = []
    act2 = 0
    first = 0
    vulnerable = 0
    for m in entries:
        v = np.asarray(m["values"])
        if not np.isfinite(v).all() or v.shape != (5, m["n"], len(COLUMNS)):
            raise ValueError("incomplete trajectories")
        act2 += int(v[:, :, 4].sum())
        first += int(v[:, :, 3].sum())
        top = transfer(v)
        if top:
            d, flip = top
            direct.append(d)
            if flip:
                changed.append(d)
        z = np.asarray(m["logits"])
        check = identify(z, v[:3, :, 1])
        if check:
            i, j, ok = check
            suffix = v[3:].mean(0)
            rare["single"].append(suffix[i] - suffix[j])
            if ok:
                rare["confirm"].append(suffix[i] - suffix[j])
        vulnerable += int(np.ptp(v[:, :, 4].mean(0)) > 0)
    return {
        "menus": len(entries),
        "runs": sum(m["n"] for m in entries) * 5,
        "act1": first,
        "act2": act2,
        "variable_act2": vulnerable,
        "rank_difference": differences(direct),
        "flips": differences(changed),
        **{k: differences(vec) for k, vec in rare.items()},
    }


@torch.no_grad()
def infer(entries, net, is_parent):
    records = []
    for j in range(0, len(entries), 32):
        menus = entries[j : j + 32]
        rows = [read_row(m) for m in menus]
        b, e, z, m = batch(rows)
        bare = net(b, torch.zeros_like(e)).masked_fill(~m, -1e7)
        full = bare + e @ net.edges
        if is_parent and (full - z).abs().max() > 5e-4:
            raise ValueError("failed graph readout")
        for i, item in enumerate(menus):
            n = item["n"]
            a = full[i, :n].double().numpy()
            raw = bare[i, :n].double().numpy()
            p, q = prob(a), prob(raw)
            base = np.array(item["logits"])
            v = np.asarray(item["values"])[3:].mean(0)
            sk = np.array([k == 18 for k, _ in item["opts"]])
            verified = identify(base, np.asarray(item["values"])[:3, :, 1])
            records.append(
                {
                    "p": p,
                    "top": int(a.argmax()),
                    "swap": int(a.argmax() != raw.argmax()),
                    "p_skip": p[sk].sum(),
                    "extreme": int(p.max() >= 0.995),
                    "shift": abs(p - q).sum() * 0.5,
                    "change": int(a.argmax() != base.argmax()),
                    "gain": (p - q) @ v,
                    "value": p @ v,
                    "confirmed": float(p[verified[0]])
                    if verified and verified[2]
                    else None,
                }
            )
    return records


def audit(entries, nets):
    rows = {k: infer(entries, v, k == "pre") for k, v in nets.items()}
    data = {"probe": compare(entries), "actors": {}, "pairs": {}}
    for k, x in rows.items():
        data["actors"][k] = {
            **{
                n: float(np.mean([r[n] for r in x]))
                for n in ("extreme", "swap", "shift", "change", "p_skip")
            },
            "confirmed": interval(
                [r["confirmed"] for r in x if r["confirmed"] is not None]
            ),
            "gain": differences([r["gain"] for r in x]),
            "value": differences([r["value"] for r in x]),
        }
    for l, r in (
        ("bridge", "pre"),
        ("horizon", "bridge"),
        ("confirm", "horizon"),
        ("confirm", "single"),
        ("single", "horizon"),
    ):
        pairs = list(zip(rows[l], rows[r], strict=True))
        data["pairs"][l + "-" + r] = {
            "switches": sum(a["top"] != b["top"] for a, b in pairs),
            "tv": interval([abs(a["p"] - b["p"]).sum() * 0.5 for a, b in pairs]),
            "value": differences([a["value"] - b["value"] for a, b in pairs]),
        }
    return data


def run(step):
    torch.set_num_threads(1)
    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in lock().items()):
        raise ValueError("panel changed")
    models = {}
    report = {"step": step, "inputs": lock(), "models": {}}
    for k in ("pre", *ARMS):
        path = PRE if k == "pre" else OUT / k / f"step{step}"
        model = Scratch()
        model.load_state_dict(
            torch.load(path / "scratch.pt", map_location="cpu", weights_only=True)
        )
        if not torch.equal(model.edges, torch.tensor(COEFS["strong"])):
            raise ValueError("unexpected graph")
        models[k] = model.eval()
        report["models"][k] = identity(path)
    for h in HEROES:
        starts = [m["opening"] for m in panel[h]]
        if (
            starts != sorted(set(starts))
            or not set(starts) <= set(FIXED)
            or any(r["hero"] != h or r["floor"] < 9 for r in panel[h])
        ):
            raise ValueError("menu selection")
        r = audit(panel[h], models)
        report[h] = r
        print(
            h,
            r["probe"]["menus"],
            r["probe"]["act2"],
            [(k, round(x["swap"] * len(starts))) for k, x in r["actors"].items()],
        )
    name = "fixed" if step == STEPS else f"fixed{step}"
    Path(f"results/graph34-{name}.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]) if sys.argv[1:] else STEPS)
