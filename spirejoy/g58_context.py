"""Post-test diagnostic only. Compare the graph and learned probabilities on actual offers."""

import json
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import encode
from g57_context import GRAPH, SUPPORT, study
from g58_eval import file, read
from v8_collect import digest

KEYS = ("full", "private", "course", "flat", "rank", "shared", "win", "strict", "pre")


def main():
    v = load_vocab()
    groups = json.loads(GRAPH.read_text())["roles"]
    out = {"roles": SUPPORT, "source": digest(GRAPH), "files": {}}
    for k in KEYS:
        out[k] = {h: study(items, v, groups) for h, items in read(k).items()}
        out["files"][k] = digest(file(k))
        print(k, [x["menus"]["all"]["n"] for x in out[k].values()], flush=True)
    Path("results/graph58-context.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
