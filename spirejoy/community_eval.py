"""Evaluation only. Stream a gzip Spire Codex export. Retain counts, never players."""

import gzip
import statistics
import sys
from collections import Counter
from pathlib import Path

SOURCE = "https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz"
ROLES = ("IRONCLAD", "SILENT")


def summarize(records):
    sizes = {k: [] for k in ROLES}
    off = {k: Counter() for k in ROLES}
    pick = {k: Counter() for k in ROLES}
    runs = Counter()
    for d in records:
        if (
            d["ascension"] != 10
            or d["modifiers"]
            or d["was_abandoned"]
            or d["game_mode"] != "standard"
            or len(d["players"]) != 1
            or d["build_id"] != "v0.111.0"
        ):
            continue
        p = d["players"][0]
        c = p["character"].split(".")[-1]
        if c not in ROLES:
            continue
        runs[c] += 1
        if d["win"]:
            sizes[c].append(len(p["deck"]))
        for act in d["map_point_history"]:
            for floor in act:
                if floor["map_point_type"] == "shop" or not floor["player_stats"]:
                    continue
                for v in floor["player_stats"][0].get("card_choices", []) or []:
                    k = v["card"]["id"].removeprefix("CARD.").removesuffix("_CARD")
                    off[c][k] += 1
                    pick[c][k] += int(v["was_picked"])
    out = {}
    for c in ROLES:
        s = sizes[c]
        if not s:
            continue
        out[c] = {
            "n": runs[c],
            "wins": len(s),
            "mean": statistics.mean(s),
            "median": statistics.median(s),
            "quartiles": statistics.quantiles(s, n=4, method="inclusive")
            if len(s) > 1
            else [],
            "cards": {k: [pick[c][k], off[c][k]] for k in sorted(off[c])},
        }
    return out


def main():
    import orjson

    total = 0

    def read():
        nonlocal total
        with gzip.open(sys.stdin.buffer, "rb") as f:
            for total, line in enumerate(f, 1):
                if total % 50000 == 0:
                    print(total, flush=True)
                if b'"ascension":10' in line or b'"ascension": 10' in line:
                    yield orjson.loads(line)

    out = summarize(read())
    if set(out) != set(ROLES):
        raise ValueError("Incomplete export")
    path = Path("runs/v5/community.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps({"total": total, "out": out}))


if __name__ == "__main__":
    main()
