"""Held-out case study only. Fork the first legal use in every primary acquisition."""

import json
from pathlib import Path
from unittest.mock import patch

import g129_startup as probe
import g139_cases as prior
import g140_play as play
from g26_eval import encode
from g65_panel import paired
from g140_natural import nested
from v8_collect import digest


def main():
    src = play.BASE / "joint-opportunity.json"
    stats = json.loads(src.read_text())["data"][probe.CARD]
    nodes = json.loads(prior.GRAPH.read_text())["nodes"]
    focus = set(next(n for n in nodes if n["id"] == probe.CARD)["groups"][0]["targets"])
    words = {
        i: prior.name(t) for i, (kind, t) in prior.vocab().items() if kind == "card"
    }
    entries = []
    with (
        patch.multiple(prior, play=play, nested=nested),
        patch.object(probe, "play", play),
        patch.object(probe.data, "BIN", play.BIN),
    ):
        for r in play.read("joint")["Silent"]:
            if probe.CARD not in r["usage"]:
                continue
            d = prior.analyze(r, words, focus)
            d["first"] = probe.one(r)
            entries.append(d)
            print(d["opening"], d["at"], len(d["uses"]), flush=True)
    items = [v["first"] for v in entries if v["first"] is not None]
    if len(items) != stats["legal"] or len(entries) != stats["picked"]:
        raise ValueError("missing exposure")
    paths = (
        src,
        prior.GRAPH,
        play.file("joint"),
        "g140_startup.py",
        "g139_cases.py",
        "g140_natural.py",
        "g129_startup.py",
        "g128_data.py",
        "g55_bank.py",
        "g56_policy.py",
        "v9_data.py",
    )
    doc = {
        "actors": {"joint": play.stamp("joint")},
        "source": {str(p): digest(Path(p)) for p in paths},
        "runs": entries,
        "support_set": sorted(focus),
        "reps": probe.REPEATS,
        "delta": {
            key: paired([t[key][0] - t[key][1] for t in items])
            for key in ("cleared", "battle_score", "marked_auto", "later_discard")
        }
        if items
        else {},
    }
    Path("results/graph140-startup.json").write_text(encode(doc) + "\n")
    print(doc["delta"])


if __name__ == "__main__":
    main()
