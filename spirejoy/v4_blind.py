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


def folder(version):
    if version == "V7i":
        return Path("runs/v7/independent")
    return (
        D
        if version == "V4"
        else Path({"V5": "runs/v5", "V6-R": "runs/v6", "V7": "runs/v7"}[version])
    )


def render(version="V4"):
    root = folder(version)
    source = root
    exclude = set()
    if version == "V7i":
        source = folder("V7")
        other = source / "blind-key.json"
        if not other.exists():
            render("V7")
        exclude = {seed for _, _, seed in json.loads(other.read_text()).values()}
        root.mkdir(parents=True, exist_ok=True)
    bank = root / "blind-key.json"
    if version == "V5":
        from v5_train import OUTPUT

        latest = json.loads((OUTPUT / "training.json").read_text())["fingerprint"]
    if version == "V6-R":
        from v6_scale import CONFIG

        latest = json.loads(CONFIG.read_text())["policy"]
    if version in ("V7", "V7i"):
        from v7_data import OUT

        latest = json.loads((OUT / "training.json").read_text())["variants"][
            version.lower()
        ]
    stamp = json.loads((D / "training.json").read_text())["fingerprint"]
    rng = random.Random(
        {"V4": 47439, "V5": 57439, "V6-R": 67439, "V7": 77439, "V7i": 77440}[version]
    )
    cases = {}
    key = {}
    for c in ROLES:
        seeds = list(TEST[:64] if version == "V4" else TEST[:96])
        if version in ("V6-R", "V7", "V7i"):
            seeds = [s for s in TEST if s not in exclude]
        rng.shuffle(seeds)
        rows = []
        for i, arm in enumerate(("Instinct", version)):
            group = []
            for s in seeds[i::2]:
                pair = load(D / "paired" / stamp / f"{c}-{s}.gz")
                if pair["policy"] != stamp:
                    raise ValueError("Mismatched validation runs")
                d = pair if i else pair["reference"]
                if i and version != "V4":
                    d = load(source / "paired" / latest / f"{c}-{s}.gz")
                    if d["policy"] != latest or (d["seed"], d["role"], d["agent"]) != (
                        s,
                        c,
                        pair["agent"],
                    ):
                        raise ValueError("Mismatched blind comparison")
                if d["outcome"] == "won":
                    group.append(d)
                    if version in ("V6-R", "V7", "V7i") and len(group) == 12:
                        break
            for d in rng.sample(group, 12):
                k = f"{rng.getrandbits(64):016x}"
                key[k] = [c, arm, d["seed"]]
                rows.append(example(d, k))
        rng.shuffle(rows)
        cases[c] = rows
    if bank.exists() and json.loads(bank.read_text()) != key:
        raise ValueError("The local comparison already exists for another model")
    bank.write_text(json.dumps(key, indent=2))
    page = Path("v2_blind.tpl").read_text()
    page = page[: page.index("let feedback={}")] + page[page.index("function usage(") :]
    for a, b in [
        ("+choice(x,n,y)", ""),
        (",choices:feedback", ""),
        ("，或直接点你想选的牌", ""),
        ("导出的选牌、评分和备注", "导出的评分和备注"),
        ("第二轮　·　开发集", f"{version}　·　胜局盲评"),
        ("可能出现相同种子", "同一角色不重复种子"),
        ("开发集只用于校准。", "3 分及以上计为爽局。"),
        (
            "哪一抓你会换？你想围绕哪张牌来打？",
            "这局的核心是什么？哪里让你觉得爽，或者不够爽？",
        ),
        ("spirejoy-v2-__RUN__", f"spirejoy-{version.lower()}-review"),
        ("__CASES__", json.dumps(cases, ensure_ascii=False).replace("</", "<\\/")),
    ]:
        page = page.replace(a, b)
    if any(x in page for x in ("__RUN__", "choice(x,n,y)", "feedback", "__CASES__")):
        raise ValueError("Unresolved template")
    (root / "blind.html").write_text(page)


def score(path, version="V4"):
    bank = json.loads(
        (BANK if version == "V4" else folder(version) / "blind-key.json").read_text()
    )
    data = json.loads(path.read_text())
    if data["version"] != f"spirejoy-{version.lower()}-review" or "choices" in data:
        raise ValueError("Expected the matching rating-only survey")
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
    parser.add_argument(
        "--version", choices=("V4", "V5", "V6-R", "V7", "V7i"), default="V4"
    )
    args = parser.parse_args()
    if args.export:
        print(score(args.export, args.version))
    else:
        render(args.version)
