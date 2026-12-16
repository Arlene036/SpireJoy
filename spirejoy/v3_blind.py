"""Create a separate blind comparison on held-out wins. Keep the key local."""

import argparse
import json
import random
from pathlib import Path

from v2_blind import example
from v2_env import ROLES, ROOT, load
from v2_feedback import import_ratings
from v3_data import TEST, D

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--upside", action="store_true")
parser.add_argument("ratings", type=Path, nargs="*")
args = parser.parse_args() if __name__ == "__main__" else parser.parse_args([])
BANK = "upside32" if args.upside else "credit32"
if args.upside:
    from v3_confirm import BASE, CAND, CONFIRM

    seeds_for_panel = CONFIRM
else:
    BASE = ROOT / "test_blend"
    CAND = D / "credit/test"
    seeds_for_panel = TEST


def record(role, arm, seed):
    folders = {"v2": BASE, "v3": CAND}
    return load(folders[arm] / f"{role}-{seed}.gz")


def render():
    rng = random.Random(14827)
    cases = {}
    bank = {}
    for c in ROLES:
        seeds = list(seeds_for_panel)
        rng.shuffle(seeds)
        rows = []
        for i, m in enumerate(("v2", "v3")):
            wins = [
                r for s in seeds[i::2] if (r := record(c, m, s))["outcome"] == "won"
            ]
            for d in rng.sample(wins, 6):
                key = f"{rng.getrandbits(64):016x}"
                bank[key] = [c, m, d["seed"]]
                rows.append(example(d, key))
        rng.shuffle(rows)
        cases[c] = rows
    dest = ROOT / f"{BANK}-bank.json"
    if dest.exists() and json.loads(dest.read_text()) != bank:
        raise ValueError(
            "Bank changed. Assign a fresh key before generating another survey."
        )
    dest.write_text(json.dumps(bank, indent=2))
    page = (
        Path("v2_blind.tpl")
        .read_text()
        .replace("第二轮　·　开发集", "第三轮　·　独立盲评")
        .replace(
            "每个角色各抽取原版和候选策略的 12 场胜利，可能出现相同种子。",
            "每个角色混排两种策略各 6 场胜利，同一角色不重复种子。",
        )
        .replace("开发集只用于校准。", "3 分及以上算爽局。")
        .replace("以便后续训练", "用于独立评估")
        .replace("__RUN__", BANK)
        .replace(
            "__CASES__", json.dumps(cases, ensure_ascii=False).replace("</", "<\\/")
        )
    )
    (D / ("blind-upside.html" if args.upside else "blind.html")).write_text(page)


if __name__ == "__main__":
    if not args.ratings:
        render()
    else:
        output = import_ratings(args.ratings, bank=BANK, reader=record)
        (D / f"{BANK}-private.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=2)
        )
        print(output["counts"])
