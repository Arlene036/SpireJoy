"""Hold starting probabilities and four-stream outcomes fixed across policies."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g33_fixed import interval
from g35_stage_audit import state
from g40_fixed import compare, readout
from g40_menus import OUT as PANEL
from g40_menus import lock
from g41_context import partial
from g41_resume import make
from g43_design import ARMS, OUT, POLICIES, STEPS
from g43_eval import lock as actor_lock
from g43_temperature import matched


def strata(menus, start, current):
    data = defaultdict(list)
    all_pairs = []
    deltas = []
    for m, s, v in zip(menus, start, current, strict=True):
        values = np.asarray(m["values"])[1:]
        q = 0.5 * (values[:, :, 2] + values[:, :, 5])
        if q.shape != (4, len(m["opts"])) or not np.isfinite(q).all():
            raise ValueError("incomplete prices")
        origin = s[1]["p"]
        top = origin.argmax()
        p = v[1]["p"]
        deltas.append((p - origin) @ q.mean(0))
        # Count an action once per menu against the original top action.
        for i, (kind, _) in enumerate(m["opts"]):
            d = q[:, i] - q[:, top]
            if i == top:
                continue
            group = (
                "better" if (d > 1e-9).all() else "worse" if (d < -1e-9).all() else None
            )
            if not group:
                continue
            triple = (float(origin[i]), float(p[i]), int(i == p.argmax()))
            label = "skip" if kind == 18 else "card"
            data[group + "_" + label].append(triple)
            if origin[i] < 0.01:
                data["rare_" + group].append(triple)
                data["rare_" + group + "_" + label].append(triple)
        a, b = np.where(((q[:, :, None] - q[:, None, :]) > 1e-9).all(0))
        if len(a):
            all_pairs.append(
                float(((p[a] > p[b]).astype(float) + 0.5 * (p[a] == p[b])).mean())
            )
    return {
        "menus": len(menus),
        "ranked_menus": len(all_pairs),
        "pair_accuracy": interval(all_pairs),
        "value_delta": interval(deltas),
        "skip": float(np.mean([r[1]["skip"] for r in current])),
        "top_skip": sum(
            int(m["opts"][r[1]["top"]][0] == 18)
            for m, r in zip(menus, current, strict=True)
        ),
        "extreme": sum(int(r[1]["p"].max() >= 0.995) for r in current),
        "strata": {
            k: {
                "n": len(v),
                "old": float(np.mean([x[0] for x in v])),
                "new": float(np.mean([x[1] for x in v])),
                "top": sum(x[2] for x in v),
            }
            for k, v in sorted(data.items())
        },
    }


def measure(step):
    panel = json.loads((PANEL / "panel.json").read_text())
    meta = lock()
    if any(panel[k] != v for k, v in meta.items()):
        raise ValueError("fixed panel changed")
    net, _ = make()
    models = {"joy43": POLICIES["joy43"], "parent43": POLICIES["parent43"]}
    models.update(
        {
            a + "43": OUT / a / f"step{step}"
            for a in ARMS
            if (OUT / a / f"step{step}/scratch.pt").exists()
        }
    )
    if step == STEPS:
        if len(models) != len(ARMS) + 2:
            raise ValueError("incomplete actors")
        for key in models:
            actor_lock(key)
    output = {"inputs": meta, "step": step, "actors": {}}
    anchor = {}
    controls = {}
    output["temperature"] = {}
    for key, path in models.items():
        net.load_state_dict(state(path))
        section = output["actors"][key] = {}
        for h in HEROES:
            ms = panel[h]
            records = readout(net.eval(), ms, False)
            if key in ("joy43", "parent43"):
                anchor[key, h] = records
            ref = anchor[
                "joy43" if key in ("joy43", "strict43", "rank43") else "parent43", h
            ]
            section[h] = dict(
                strata(ms, ref, records),
                on_off=compare(records, 1, 0),
                four_on=compare(records, 4, 1),
                graph=partial(ms, ref, records),
            )
            if key in ("strict43", "practice43"):
                controls[key, h] = records
            if key in ("rank43", "combine43"):
                label = "strict43" if key == "rank43" else "practice43"
                if (label, h) in controls:
                    output["temperature"].setdefault(key, {})[h] = matched(
                        ms, controls[label, h], records
                    )
            d = section[h]
            print(
                key,
                h,
                d["top_skip"],
                round(d["skip"], 4),
                round(d["pair_accuracy"][0], 4),
                d["strata"].get("rare_better", {}).get("top", 0),
                flush=True,
            )
    dest = (
        Path("results/graph43-fixed.json")
        if step == STEPS
        else OUT / f"fixed-{step}.json"
    )
    dest.write_text(encode(output) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    measure(int(sys.argv[1]) if len(sys.argv) > 1 else STEPS)
