"""Independent draft and boss interventions plus inference parity checks."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g44_fixed import predict
from g45_fixed import infer
from g45_train import bias
from g46_diagnose import preference
from g46_fixed import corrected
from g46_train import paired
from g47_data import OUT, START
from g47_play import ARMS, collect, config
from g47_train import read_boss
from v9_data import decode


def split_logits(k, ref, free, gate, g, mode, scale):
    take = k == 17
    skip = k == 18
    if not take.any() or skip.sum() > 1 or not np.all(take | skip | (k == 19)):
        return ref.copy()
    condition = ref.copy() if mode == "gate" else free + scale * g
    z = ref.copy()
    z[take] = condition[take]
    lse = np.logaddexp.reduce
    if skip.any():
        odds = (
            lse(ref[take]) - ref[skip][0]
            if mode == "rank"
            else prob(free[take]) @ gate[take]
        )
        z[take] += odds - lse(z[take])
        z[skip] = 0.0
    active = take | skip
    if not active.all():
        z[active] += lse(ref[active]) - lse(z[active])
    return z


def policies(rows, keys):
    ref = corrected(rows, "swap")
    r = infer(rows, (OUT / "rank").resolve())
    a = infer(rows, (OUT / "gate").resolve())
    result = {"parent47": ref}
    for key in keys:
        cfg = config(key)
        if cfg["mode"] is None:
            result[key] = ref
            continue
        result[key] = [
            split_logits(
                x["cls_kind"],
                old,
                l - bias(x),
                u - x["baseline"],
                bias(x),
                cfg["mode"],
                cfg["gain"],
            )
            for x, old, l, u in zip(rows, ref, r, a, strict=True)
        ]
    return result


def draft(rows):
    keys = ("rank47", "gate47", "draft47", "off47", "unit47", "heavy47")
    by = policies(rows, keys)
    out = {}
    ref = by["parent47"]
    for key, ls in by.items():
        effects = defaultdict(list)
        changed = 0
        skip_error = 0.0
        for i, (r, z, old) in enumerate(zip(rows, ls, ref, strict=True)):
            p, base = prob(z), prob(old)
            q = preference(r, "new", True).mean(0)
            j = r["new"][4:, :, 1].mean(0)
            effects["q"].append((p - base) @ q)
            effects["joy"].append((p - base) @ j)
            effects["tv"].append(abs(p - base).sum() / 2)
            changed += int(z.argmax() != old.argmax())
            k = r["cls_kind"]
            skip = k == 18
            if not skip.any():
                continue
            take = k == 17
            check = (
                prob(by["draft47"][i])
                if key in ("off47", "unit47", "heavy47")
                else base
                if key == "rank47"
                else None
            )
            if check is not None:
                skip_error = max(skip_error, abs(p[skip].sum() - check[skip].sum()))
            effects["skip"].append(p[skip].sum())
            # Screen with streams 1-4, confirm on 5-8. No card-specific filters.
            m = preference(r, "new")
            if np.all(m[:, skip] > m[:, take] + 1e-9):
                effects["initial_skip"].append(p[skip].sum())
                if q[skip][0] > q[take].max() + 1e-9:
                    effects["confirmed_skip"].append(p[skip].sum())
                    effects["picked_skip"].append(float(skip[z.argmax()]))
            elif (
                (m[:, take] > m[:, skip] + 1e-9).all(0) & (q[take] > q[skip][0] + 1e-9)
            ).any():
                effects["confirmed_card"].append(p[skip].sum())
        if skip_error > 1e-10:
            raise ValueError("conditional gain leaked into skip")
        out[key] = {
            "changed": changed,
            "max_skip_error": skip_error,
            "counts": {k: len(v) for k, v in effects.items()},
            "effects": {k: interval(v) for k, v in effects.items()},
        }
    g = defaultdict(list)
    flips = defaultdict(int)
    for i, r in enumerate(rows):
        take = r["cls_kind"] == 17
        b = bias(r)[take]
        if np.ptp(b) <= 1e-6:
            continue
        initial = by["off47"][i][take]
        q = preference(r, "new", True)[:, take].mean(0)
        j = r["new"][4:, take, 1].mean(0)
        for key in ("draft47", "unit47", "heavy47"):
            z = by[key][i][take]
            d = prob(z) - prob(initial)
            flips[key] += int(z.argmax() != initial.argmax())
            g[key].append([d @ b, d @ q, d @ j])
    out["conditional"] = {
        k: {
            "menus": len(v),
            "changed": flips[k],
            "means": [interval(x) for x in np.array(v).T],
        }
        for k, v in g.items()
    }
    return out


def combat(rows):
    result = {}
    for k in ("boss", "clear"):
        by = defaultdict(list)
        pred = infer(rows, (OUT / k).resolve())
        for r, z in zip(rows, pred, strict=True):
            v = np.mean(r["returns"], 0)
            old = r["baseline"].astype(float)
            by[r["case"]].append(
                [float(z.argmax() != old.argmax()), *((prob(z) - prob(old)) @ v[:, :3])]
            )
        m = np.asarray([np.mean(a, axis=0) for a in by.values()])
        result[k] = {
            "n": len(rows),
            "roots": len(by),
            "mean": [interval(x) for x in m.T],
        }
    return result


def check(key):
    groups = defaultdict(list)
    with TemporaryDirectory() as tmp:
        for h in HEROES:
            for i in range(4):
                path = Path(tmp) / "rows"
                out = collect(key, h, 137000000 + i, 973, save=path)
                if out != collect(key, h, 137000000 + i, 973):
                    raise ValueError("logging changed policy")
                _, g, _, _, actions = out
                edges = {idx: x for idx, _, _, _, x, _ in g["kg"]}
                for r in decode(path):
                    if r["dtype"] == 10:
                        r["edge"] = edges[r["index"]]
                        groups["draft"].append(r)
                    elif r["dtype"] == 1:
                        groups["boss" if actions[r["index"]][2] else "turn"].append(r)
                    elif r["is_combat"]:
                        groups["choice"].append(r)
    out = {}
    for group, rows in groups.items():
        pred = predict(rows, START[{"draft": 1, "choice": 3}.get(group, 2)])
        for r, z in zip(rows, pred, strict=True):
            r["baseline"] = z.astype(np.float32)
        if group == "draft":
            pred = policies(rows, [key])[key]
        elif group != "choice":
            pred = corrected(rows, "tactical")
            boss = ARMS[key][3]
            if group == "boss" and boss:
                for r, z in zip(rows, pred, strict=True):
                    r["baseline"] = z.astype(np.float32)
                pred = infer(rows, (OUT / boss).resolve())
        temp = 1.0 if group == "draft" else config(key)["temperature"]
        err = max(
            np.max(abs(r["logits"] - z / temp)) for z, r in zip(pred, rows, strict=True)
        )
        if err > 5e-4:
            raise ValueError((key, group, err))
        out[group] = {"n": len(rows), "error": float(err)}
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, info = paired("panel")
    fights, meta = read_boss("panel")
    results = {"draft_panel": info, "boss_panel": meta}
    for h in HEROES:
        results[h] = {
            "draft": draft([r for r in rows if r["hero"] == h]),
            "combat": combat([r for r in fights if r["hero"] == h]),
        }
    results["checks"] = {
        k: check(k)
        for k in (
            "rank47",
            "gate47",
            "joint47",
            "off47",
            "unit47",
            "heavy47",
            "clear47",
            "cool47",
        )
    }
    Path("results/graph47-fixed.json").write_text(encode(results) + "\n")
