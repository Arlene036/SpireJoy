"""One post-test replay. Strip the planner from recorded logits at identical states."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g56_eval import file, read
from g56_play import settings
from g56_policy import offset
from v8_collect import digest
from v9_data import decode


def mass(logits, mask):
    x = np.exp(logits - logits.max())
    return float(x[mask].sum() / x.sum())


def main():
    key, h, name = "full", "Silent", "MASTER_PLANNER"
    vocab = load_vocab()
    cases = []
    for r in read(key)[h]:
        if "picked" not in r["usage"].get(name, []):
            continue
        cmd, env = settings(key, h, r["opening"], False)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace"
            cmd[5:7] = ["trace-cal", p]
            g = json.loads(execute(cmd, env).stdout)
            if any(g[k] != r[k] for k in ("floor", "won", "picks")):
                raise ValueError("different replay")
            picks = {
                idx: vocab[opts[a][1]][1] if opts[a][0] == 17 else "SKIP"
                for _, _, opts, a, idx in g["picks"]
            }
            probes = {r[0]: r for r in g["probes51"]}
            ids = [
                k
                for k, (t, v) in vocab.items()
                if t == "card" and v.removesuffix("_CARD") == name
            ]
            first = min(j for j, n in picks.items() if n.removesuffix("_CARD") == name)
            opportunities = []
            for row in decode(p):
                j = row["index"]
                if j <= first or row["dtype"] != 1 or j not in probes:
                    continue
                m = np.isin(row["cat"][row["cls_tok"], 17], ids) & np.isin(
                    row["cls_kind"], [1, 2]
                )
                if m.any():
                    bonus = offset(probes[j][5])
                    z = row["logits"].astype(float)
                    opportunities.append(
                        {
                            "after": picks[max(i for i in picks if i < j)],
                            "combat": probes[j][1],
                            "turn": probes[j][2],
                            "policy": mass(z - bonus, m),
                            "sampled": mass(z, m),
                            "played": bool(m[row["a"]]),
                        }
                    )
            cases.append(
                {
                    "opening": r["opening"],
                    "floor": r["floor"],
                    "rewards": list(picks.values()),
                    "initial": next(x[1] for x in g["kg"] if x[0] == first),
                    "opportunities": opportunities,
                }
            )
    Path("results/graph56-case.json").write_text(
        encode({"cases": cases, "source": digest(file(key))}) + "\n"
    )


if __name__ == "__main__":
    main()
