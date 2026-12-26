"""Was the triggering copy in the permanent deck? Evaluation only."""

import json
from pathlib import Path

from g34_sources import inspect
from g35_report import save
from g35_strict import MODELS, read


def main():
    data = json.loads(Path("results/graph35-fresh.json").read_text())
    data["locks"] = {k: {"model": m} for k, m in data["models"].items()}
    briefs = {
        k: inspect(k, data, reader=read, policies=MODELS)
        for k in ("pretrain", "finetune")
    }
    save("-receipts", briefs)
    for key, stats in briefs.items():
        print(key, stats)


if __name__ == "__main__":
    main()
