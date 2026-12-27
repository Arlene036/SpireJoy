"""Is one sampled suffix likely to give a draft any win signal? Training roots only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g57_context import soft
from g69_distance import prefixes
from g69_play import ARMS, configured, folder, stamp
from g69_schedule import schedule
from joyrm.settled30 import evaluate
from v8_collect import digest

REPS = 64


def inspect(hero, opening, cfg, p, vocab):
    cmd, env = configured(
        folder(cfg), hero, opening, 6908000, cfg.horizon, cfg.mode, cfg.graph
    )
    with TemporaryDirectory() as tmp:
        cmd[5:7] = ["sweep", Path(tmp) / "roll", str(len(p))]
        env.update(
            SPIRE_PREFIX62=encode(p),
            SPIRE_TRAIL54="1",
            SPIRE_FORK53="10",
            SPIRE_REPS53=str(REPS + 1),
        )
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
    act, floor, menu, pick, index = g["picks"][0]
    n = len(menu)
    if (
        index != len(p)
        or g["restart62"] != index
        or g["trace54"][:index] != p
        or any(g[k] != arms[pick][k] for k in ("deck", "floor", "won", "bosses"))
        or any(x["retry"] or x["practice"] or "cap" in x for x in [g, *arms])
        or [x["fork"] for x in arms]
        != [[index, act, t, a] + [n] for t in range(REPS + 1) for a in range(n)]
        or g["kg"][0][0] != index
    ):
        raise ValueError("invalid legal fork")
    q = soft(np.array(g["kg"][0][-1]))
    won = np.array([int(x["won"]) for x in arms[n:]]).reshape(REPS, n)
    joy = np.array([evaluate(x, full=True)["joy"] for x in arms[n:]]).reshape(REPS, n)
    return {
        "hero": hero,
        "opening": opening,
        "floor": floor,
        "index": index,
        "cards": [vocab[t][1] if k == 17 else f"action-{k}" for k, t in menu],
        "probability": q.tolist(),
        "wins": won.sum(axis=0).tolist(),
        "average_joy": joy.mean(axis=0).tolist(),
        "different": int((np.ptp(won, axis=1) > 0).sum()),
        "first_half": won[: REPS // 2].sum(axis=0).tolist(),
        "second_half": won[REPS // 2 :].sum(axis=0).tolist(),
    }


if __name__ == "__main__":
    out = {
        "actor": stamp("full"),
        "source": digest(Path(__file__)),
        "streams": REPS,
        "rows": [],
    }
    vocab = load_vocab()
    for h, s, variants in prefixes(schedule()):
        row = inspect(h, s, ARMS["full"], variants["draft"], vocab)
        out["rows"].append(row)
        print(row, flush=True)
    Path("results/graph69-draft.json").write_text(encode(out) + "\n")
