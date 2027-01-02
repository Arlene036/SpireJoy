"""Independent legal opportunity review of the normal-search policy arms."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g125_opportunity as grade
import g133_play as play
from g26_eval import encode
from v8_collect import digest

KEYS = ("fixed", "branch", "anchor", "limit", "guard")


def scope():
    return patch.multiple(grade, settings=play.settings, read=play.read, file=play.file)


def collect(key, n):
    if key not in KEYS:
        raise ValueError("invalid policy")
    root = play.BASE / (key + "-opportunity.json")
    rows = play.read(key)
    result = {"records": digest(play.file(key)), "heroes": {}}
    with ProcessPoolExecutor(n) as pool:
        for h, cohort in rows.items():
            with patch.object(grade, "read", lambda _, hero=h, rs=cohort: {hero: rs}):
                data = grade.report(key, pool)["data"]
            result["heroes"][h] = data
    result["data"] = {
        c: result["heroes"][h][c]
        for h, cards in (
            ("Silent", ("MASTER_PLANNER", "CORROSIVE_WAVE", "GRAND_FINALE")),
            ("Ironclad", ("JUGGLING", "THRASH", "STOKE")),
        )
        for c in cards
    }
    if set(result["data"]) != set(grade.prior.CARDS):
        raise ValueError("unmapped cohort")
    root.write_text(encode(result))
    print(key, result["data"]["MASTER_PLANNER"], flush=True)


def report():
    results = {}
    for k in KEYS:
        x = json.loads((play.BASE / (k + "-opportunity.json")).read_text())
        if x["records"] != digest(play.file(k)):
            raise ValueError("stale actor summary")
        results[k] = x
    results["code"] = {
        f: digest(Path(f))
        for f in (
            "g133_opportunity.py",
            "g133_play.py",
            "g124_opportunity.py",
            "g125_opportunity.py",
        )
    }
    Path("results/graph133-opportunity.json").write_text(encode(results) + "\n")


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    with scope():
        for k in sys.argv[2:]:
            if k == "report":
                report()
            else:
                collect(k, int(sys.argv[1]))
