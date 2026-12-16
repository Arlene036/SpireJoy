"""Local evaluation only. No player decisions in the questionnaire or model."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from v2_blind import example
from v2_env import ROLES, load
from v4_data import TEST, D

BANK = D / "blind-key.json"


def render():
    stamp = json.loads((D / "training.json").read_text())["fingerprint"]
    rng = random.Random(47439)
    cases = {}
    key = {}
    for c in ROLES:
        seeds = list(TEST[:64])
        rng.shuffle(seeds)
        rows = []
        for i, arm in enumerate(("Instinct", "V4")):
            group = []
            for s in seeds[i::2]:
                pair = load(D / "paired" / stamp / f"{c}-{s}.gz")
                if pair["policy"] != stamp:
                    raise ValueError("Mismatched validation runs")
                d = pair if i else pair["reference"]
                if d["outcome"] == "won":
                    group.append(d)
            for d in rng.sample(group, 12):
                k = f"{rng.getrandbits(64):016x}"
                key[k] = [c, arm, d["seed"]]
                rows.append(example(d, k))
        rng.shuffle(rows)
        cases[c] = rows
    if BANK.exists() and json.loads(BANK.read_text()) != key:
        raise ValueError("The local comparison already exists for another model")
    BANK.write_text(json.dumps(key, indent=2))
    page = Path("v2_blind.tpl").read_text()
    page = page[: page.index("let feedback={}")] + page[page.index("function usage(") :]
    for a, b in [
        ("+choice(x,n,y)", ""),
        (",choices:feedback", ""),
        ("，或直接点你想选的牌", ""),
        ("导出的选牌、评分和备注", "导出的评分和备注"),
        ("第二轮　·　开发集", "V4　·　胜局盲评"),
        ("可能出现相同种子", "同一角色不重复种子"),
        ("开发集只用于校准。", "3 分及以上计为爽局。"),
        (
            "哪一抓你会换？你想围绕哪张牌来打？",
            "这局的核心是什么？哪里让你觉得爽，或者不够爽？",
        ),
        ("spirejoy-v2-__RUN__", "spirejoy-v4-review"),
        ("__CASES__", json.dumps(cases, ensure_ascii=False).replace("</", "<\\/")),
    ]:
        page = page.replace(a, b)
    if any(x in page for x in ("__RUN__", "choice(x,n,y)", "feedback", "__CASES__")):
        raise ValueError("Unresolved template")
    (D / "blind.html").write_text(page)


def score(path):
    bank = json.loads(BANK.read_text())
    data = json.loads(path.read_text())
    if data["version"] != "spirejoy-v4-review" or "choices" in data:
        raise ValueError("Expected the V4 rating-only survey")
    result = defaultdict(lambda: {"rated": 0, "joy": 0})
    for k, v in data["ratings"].items():
        c, m, _ = bank[k]
        if v is None:
            continue
        if type(v) is not int or not 0 <= v <= 5:
            raise ValueError("Invalid score")
        group = result[c + "/" + m]
        group["rated"] += 1
        group["joy"] += int(v >= 3)
    return dict(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", nargs="?", type=Path)
    args = parser.parse_args()
    if args.export:
        print(score(args.export))
    else:
        render()
