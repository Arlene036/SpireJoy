"""Post-hoc search and temperature sensitivity on identical combat menus."""

from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g57_context import soft
from g65_panel import paired
from g120_bank import BASE, FIELDS, rows
from g120_train import per_stream
from v8_collect import digest

OUT = Path("results/graph120-margin.json")
ARMS = {
    "parent": (1.0, 0.30),
    "warm": (1.0, 0.45),
    "unit": (1.0, 1.0),
    "hot": (1.0, 1.5),
    "half": (0.5, 0.30),
    "raw": (0.0, 0.30),
}


def explain(r):
    z = r["logits"].astype(float)
    offset = r["edge"][:, 0].astype(float) / 0.30
    raw = z - offset
    p = soft(z)
    if not np.allclose(p, r["prob"], atol=2e-6):
        raise ValueError("different policy")
    a = int(np.argmax(z))
    y = per_stream(r["results"])
    rare = ((y - (y @ p)[:, None] > 0.05).all(0)) & (p < 0.01)
    cases = []
    for i in np.flatnonzero(rare):
        net, search = raw[a] - raw[i], offset[a] - offset[i]
        if not np.isclose(net + search, z[a] - z[i]):
            raise ValueError("nonadditive gap")
        cases.append(
            {
                "network": net,
                "search": search,
                "total": net + search,
                "raw_prefers": int(net < 0),
                "search_larger": int(search > net),
                "action_type": int(r["cls_kind"][i]),
            }
        )
    out = {}
    for k, (strength, temp) in ARMS.items():
        q = soft((raw + strength * offset) * (0.30 / temp))
        out[k + "/top"] = int(p.argmax() != q.argmax())
        out[k + "/saturated"] = int(q.max() >= 0.995)
        out[k + "/score"] = (q - p) @ y.mean(0)
        for metric in ("clear", "stage", "local", "return", "J"):
            out[k + "/" + metric] = (q - p) @ r["results"][
                :, :, FIELDS.index(metric)
            ].mean(0)
        if rare.any():
            out[k + "/rare"] = q[rare].sum()
    return out, cases


def report():
    out = {
        "source": digest(Path(__file__)),
        "variants": {k: list(v) for k, v in ARMS.items()},
    }
    for part in ("train", "hold"):
        data = [r for r in rows(part) if r["dtype"] == 1]
        groups = {}
        for h in HEROES:
            sample = [explain(r) for r in data if r["hero"] == h]
            cases = [case for _, v in sample for case in v]
            names = sorted({k for d, _ in sample for k in d})
            groups[h] = {
                "menus": len(sample),
                "rare_menus": sum(bool(v) for _, v in sample),
                "rare_actions": len(cases),
                "kinds": dict(Counter(str(v["action_type"]) for v in cases)),
                "gaps": {
                    k: float(np.mean([case[k] for case in cases]))
                    for k in (
                        "network",
                        "search",
                        "total",
                        "raw_prefers",
                        "search_larger",
                    )
                }
                if cases
                else {},
                "estimates": {
                    k: paired([d[k] for d, _ in sample if k in d]) for k in names
                },
            }
        out[part] = {"groups": groups, "data": digest(BASE / part / "complete.json")}
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
