"""Decode late decisions for the report after interventions are complete."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import g135_confirm as confirm
import g135_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g56_policy import offset
from g129_startup import softmax
from v8_collect import digest
from v9_data import decode


def main():
    ids = vocab()
    moves = []
    check = Path("results/graph135-confirm.json")
    records = json.loads(check.read_text())
    for info, k, action, _, prefix, _ in confirm.tasks(
        json.loads(confirm.FINISH.read_text())
    ):
        if action is not None:
            continue
        i = info["index"]
        cmd, env = play.settings(k, info["hero"], info["opening"], False)
        env.update(
            SPIRE_PREFIX62=encode(prefix),
            SPIRE_TRAIL54="1",
            SPIRE_STREAM=str(confirm.STREAMS[0]),
        )
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "trace"
            cmd[5:7] = ["trace-cal", dest]
            g = json.loads(execute(cmd, env).stdout)
            row = next(t for t in decode(dest) if t["index"] == i)
        scores = next(q[5] for q in g["probes51"] if q[0] == i)
        z = np.asarray(row["logits"], dtype=float)
        p = softmax(z)
        raw = softmax(z - offset(scores) / 0.30)
        natural = next(
            r
            for r in records["rows"]
            if all(r[field] == v for field, v in info.items())
            and r["policy"] == k
            and r["forced_index"] is None
        )
        if g["trace54"][:i] != prefix or not natural["actions"].get(str(row["a"])):
            raise ValueError("wrong history")
        options = []
        for a, kind in enumerate(row["cls_kind"]):
            uid = int(row["cat"][row["cls_tok"][a], 17])
            options.append(
                {
                    "index": a,
                    "kind": int(kind),
                    "entity": name(ids[uid][1]) if kind in (1, 2) else None,
                    "raw": float(raw[a]),
                    "searched": float(p[a]),
                    "sampled": natural["actions"].get(str(a), 0),
                }
            )
        moves.append({**info, "policy": k, "options": options})
        print(
            k,
            info["turn"],
            [(x["kind"], x["entity"], x["raw"], x["searched"]) for x in options],
        )
    Path("results/graph135-actions.json").write_text(
        encode({"confirm": digest(check), "moves": moves}) + "\n"
    )


if __name__ == "__main__":
    main()
