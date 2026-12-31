"""Publish only case summaries. Preserve replay records in the ignored workspace."""

import json
from pathlib import Path

from g26_eval import encode
from g109_cases import aggregate
from g109_play import BASE
from v8_collect import digest


def reduce_cases(obj):
    rows = obj["menus"]
    counts = {k: v["sample"] for k, v in obj["summary"].items()}
    if (
        len(rows) != sum(v["menus"] for v in obj["summary"].values())
        or aggregate(rows, counts) != obj["summary"]
    ):
        raise ValueError("case summary mismatch")
    return {k: obj[k] for k in ("actor", "files", "summary", "reps")} | {
        "menu_count": len(rows)
    }


def publish(version):
    result = Path(f"results/graph109-case{version}.json")
    cache = BASE / f"case{version}.json"
    current = json.loads(result.read_text()) if result.exists() else {}
    if "menus" in current:
        if current["files"].get("g109_cases.py") != digest(Path("g109_cases.py")):
            raise ValueError("changed source")
        result.replace(cache)
    data = json.loads(cache.read_text())
    record = reduce_cases(data) | {"archive": digest(cache)}
    result.write_text(encode(record) + "\n")
    print(version, record["menu_count"])


if __name__ == "__main__":
    for v in (108, 109):
        publish(v)
