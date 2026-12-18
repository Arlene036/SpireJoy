"""Read-only local review of every legal action at the first graph disagreement."""

import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g5_evidence import trace
from g6_run import graph
from g7_run import legacy
from g9_collect import ROLES, read, weights
from g9_use import evidence, linked
from g11_eval import wait_for
from g13_first import DEST, RESULT, selected
from g13_run import ARMS, BIN, OUT
from kg_report import GRAPH, Joy16RewardModel, Pulse, load_vocab, observe_run
from switch_review import display_menu
from v9_data import decode

FOLDER = OUT / "panels"
HEAD = OUT / "amp" / "relation.json"


def tokens(item):
    h, s, g, j, _ = item
    a, b, d = weights(ARMS["amp"])
    path = FOLDER / f"{h}-{s}.bin"
    live = json.loads(
        subprocess.check_output(
            [BIN, a, b, h, str(s), "panel", path, "--draft", d],
            env=dict(os.environ, SPIRE_RELATION=str(HEAD)),
        )
    )
    if [r[:4] for r in live["picks"]] != [r[:4] for r in g["picks"]]:
        raise ValueError("panel replay mismatch")
    r = list(decode(path))[j]
    if r["a"] != g["picks"][j][3]:
        raise ValueError("incorrect token row")
    return r


def data():
    import numpy as np

    from v8_model import N

    catalog = graph()
    document = json.loads(GRAPH.read_text())
    info = {e["id"]: e["name"] for e in document["nodes"]}

    def label(name):
        return info[name.removesuffix("_CARD")]

    vocab = load_vocab()
    judge = Joy16RewardModel()
    FOLDER.mkdir(exist_ok=True)
    rows = []
    totals = {h: Counter() for h in ROLES}
    for h in ROLES:
        pulse = Pulse(h)
        cohort = selected(h, "aoff")
        with ThreadPoolExecutor(2) as pool:
            for (_, s, g, j, b), r in zip(
                cohort, pool.map(tokens, cohort), strict=True
            ):
                act, floor, opts, a, _ = g["picks"][j]
                _, held, _, raw, _, z = g["kg"][j]
                deck, relics, offers = display_menu(r, N.C)
                if (
                    sum(deck.values()) != len(held)
                    or b != int(np.argmax(raw))
                    or a != int(np.argmax(z))
                    or a == b
                ):
                    raise ValueError("context mismatch")
                options = []
                for i, ((kind, vid), title) in enumerate(
                    zip(opts, offers, strict=True)
                ):
                    f = DEST / "aoff" / f"{h}-{s}-{i}.gz"
                    wait_for(f)
                    (run,) = read(f)
                    if i == a and run != g:
                        raise ValueError("incorrect factual replay")
                    relay = bool(trace(legacy(run))["with_transfer"])
                    run.pop("kg")
                    u = observe_run(
                        run, h, "joy16", judge, pulse, vocab, document["roles"]
                    )
                    target = catalog["targets"].get(str(vid)) if kind == 17 else None
                    links = linked(held, target, catalog["sources"])
                    paid = set()
                    if u["wins"]:
                        for boss in run["bosses"].values():
                            paid.update(evidence(boss)[2])

                    def names(edges):
                        return sorted(
                            {" × ".join(label(v) for v in pair) for pair in edges}
                        )

                    options.append(
                        {
                            "title": title,
                            "full": z[i],
                            "plain": raw[i],
                            "pairs": names(links),
                            "paid": names(links & paid),
                            "transfer": relay,
                            "win": bool(u["wins"]),
                            "highlight": bool(u["high"]),
                            "R": float(u["reward"]),
                        }
                    )
                    totals[h].update(options=1)
                    if i in (a, b):
                        suffix = "_original" if i == a else "_swapped"
                        for field in ("wins", "high"):
                            totals[h][field + suffix] += int(u[field])
                rows.append(
                    {
                        "hero": "战士" if h == ROLES[0] else "猎人",
                        "act": act,
                        "floor": floor,
                        "opening": s,
                        "deck": list(deck.items()),
                        "relics": relics,
                        "options": options,
                        "on": a,
                        "off": b,
                    }
                )
    wait_for(RESULT)
    ref = json.loads(RESULT.read_text())["roles"]
    for h, d in totals.items():
        if any(v != ref[h][k] for k, v in d.items()):
            raise ValueError("review does not match results")
    return rows


def main():
    base = Path("knowledge/menus.html").read_text().split("</style>")[0]
    screen = Path("knowledge/forks13.html").read_text()
    entries = json.dumps(data(), allow_nan=False, ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    (OUT / "forks.html").write_text(base + screen.replace("__DATA__", entries))


if __name__ == "__main__":
    main()
