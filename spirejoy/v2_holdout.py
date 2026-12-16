"""Make a separate blind audit, without exposing either policy's identity in the HTML."""

import json
import math
import random
from pathlib import Path

from v2_blind import example
from v2_env import ROLES, ROOT, TEST, load
from v2_feedback import import_ratings


def audit_cases():
    rng = random.Random(713028)
    outcomes = json.loads((ROOT / "test-blend.json").read_text())
    bank = {}
    cases = {}
    for c in ROLES:
        assert (
            outcomes[c]["model"]["n"] == outcomes[c]["base"]["n"] == len(TEST) == 1000
        )
        # Randomly split the seed pool before sampling winners. Avoid repeated decks
        # from the same seed, even when both policies made identical decisions.
        seeds = list(TEST)
        rng.shuffle(seeds)
        groups = []
        for arm, m in enumerate(("base", "blend")):
            paths = [ROOT / f"test_{m}/{c}-{s}.gz" for s in seeds[arm::2]]
            rng.shuffle(paths)
            wins = []
            for f in paths:
                d = load(f)
                if d["outcome"] != "won":
                    continue
                key = f"{rng.getrandbits(64):016x}"
                bank[key] = [c, m, d["seed"]]
                wins.append(example(d, key))
                if len(wins) == 100:
                    break
            assert len(wins) == 100
            groups.append(wins)
        rows = []
        for start in range(0, 100, 4):
            block = groups[0][start : start + 4] + groups[1][start : start + 4]
            rng.shuffle(block)
            rows.extend(block)
        assert len({bank[row["id"]][2] for row in rows}) == 200
        for start in range(0, 200, 8):
            assert (
                sum(bank[row["id"]][1] == "base" for row in rows[start : start + 8])
                == 4
            )
        cases[c] = rows
    (ROOT / "audit-bank.json").write_text(json.dumps(bank, indent=2))
    template = Path("v2_blind.tpl").read_text()
    page = (
        template.replace("第二轮　·　开发集", "独立盲评　·　每组 8 局")
        .replace(
            "每个角色各抽取原版和候选策略的 12 场胜利，可能出现相同种子。请按你想不想亲自玩这副牌评分。开发集只用于校准。",
            "每个角色 25 组，每 8 局混排两种策略各 4 场胜利。可以随时暂停和导出。",
        )
        .replace("以便后续训练", "以便统计独立盲评结果")
        .replace(
            "__CASES__",
            json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace(
                "</", "<\\/"
            ),
        )
        .replace("__RUN__", "audit")
    )
    Path("blind_audit.html").write_text(page)


def interval(k, n):
    if not n:
        return None
    z = 1.95996398454
    den = 1 + z * z / n
    p = k / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def score():
    result = import_ratings(
        (Path.home() / "Downloads").glob("spirejoy-v2-audit*.json"),
        bank="audit",
        phase="test",
    )
    outcomes = json.loads((ROOT / "test-blend.json").read_text())
    for key, d in result["counts"].items():
        c, m = key.split("/")
        n = d["scored"]
        d["rated_fraction_joy"] = d["joy"] / n if n else None
        d["complete"] = n == 100
        d["wilson95"] = interval(d["joy"], n) if d["complete"] else None
        rate = outcomes[c]["base" if m == "base" else "model"]["rate"]
        d["estimated_joy_per_100"] = (
            100 * rate * d["joy"] / n if d["complete"] else None
        )
    (ROOT / "audit-scores.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )
    print(result["counts"])


if __name__ == "__main__":
    import sys

    if "--score" not in sys.argv:
        audit_cases()
    score()
