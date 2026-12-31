"""Bundle only checked self-trained actors and verify extracted replays."""

import json
from pathlib import Path

import g101_eval
from g54_release import archive
from g101_play import stamp
from g101_runner import BIN
from v8_collect import digest

GUIDE = """# Scratch 101 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在当前目录运行。默认 full。无需连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 249100000
uv run --no-project python play.py Silent 249100000 --model binary
uv run --no-project python play.py Silent 249100000 --model trial
uv run --no-project python play.py Silent 249100000 --model full --trace example.json
~~~

win64、joy64 对应随机起点的纯胜负、纯爽感预训练。binary、practice 训练至 128 批。
warm_control 首阶段仅通关，第二阶段和 practice 使用相同的训练设置。
fixed 和 trial 使用同一组旧权重，back 和 full 使用同一组新权重。trial、full 和 pure 在筛选当回合路线前多试一回合。pure 用纯胜负的权重，方便同搜索对照。full_net 和 fixed_net 关闭战斗搜索。cold 和 chill 降低战斗温度，reserve 额外改变搜索时的药水成本。
off 和 boost 分别关闭、放大 full 的抓牌图谱。可用 --trace 查看模拟记录。complete_j 是规则代理分。未连接游戏。
"""


def check():
    root = Path("results")

    def load(tag=""):
        return json.loads((root / ("graph101" + tag + ".json")).read_text())

    r = load()
    if r["source"] != digest(Path("g101_report.py")) or any(
        digest(Path(k)) != v for k, v in r["analyses"].items()
    ):
        raise ValueError("changed report")
    for tag, key in (
        ("audit", "audit"),
        ("choices", "picks"),
    ):
        if digest(root / f"graph101-{tag}.json") != r[key]:
            raise ValueError("changed analysis")
    for tag in ("audit",):
        info = load("-" + tag)
        if info["source"] != digest(Path(f"g101_{tag}.py")) or any(
            digest(Path(k)) != v for k, v in info["dependencies"].items()
        ):
            raise ValueError("changed computation")
    if digest(root / "graph97-navigation.json") != r["navigation"]:
        raise ValueError("changed navigation")
    dev = load("-dev")
    if (
        dev["source"] != digest(Path("g101_development.py"))
        or dev["identical_games"] != 24
    ):
        raise ValueError("development drift")
    menus = load("-intervention")
    if (
        menus["source"] != digest(Path("g101_intervention.py"))
        or menus["roots"] != digest(Path("runs/g100/fresh.jsonl"))
        or menus["search"] != digest(Path("runs/g101/search.json"))
        or menus["trained"] != stamp("full")
        or any(stamp(k) != a for k, a in menus["actors"].items())
    ):
        raise ValueError("decision test drift")
    hard = load("-hard")
    if (
        hard["source"] != digest(Path("g101_hard.py"))
        or hard["search"] != digest(Path("g101_intervention.py"))
        or hard["prefixes"] != digest(Path("runs/g101/hard/hold.jsonl"))
        or hard["scores"] != digest(Path("runs/g101/hard/tables.json"))
    ):
        raise ValueError("changed elite or boss replay")
    validation = load("-validation")
    if (
        validation["source"] != digest(Path("g101_validation.py"))
        or validation["draft_roots"] != menus["roots"]
        or validation["battle_roots"] != hard["prefixes"]
        or any(r["files"][k] != v for k, v in validation["data"].items())
    ):
        raise ValueError("validation drift")
    probe = load("-followup")
    if probe["source"] != digest(Path("g101_followup.py")):
        raise ValueError("changed checks")
    for key, name in (
        ("reader", "g92_followup.py"),
        ("reader_examples", "g94_examples.py"),
        ("branch", "g90_recheck.py"),
    ):
        if probe[key] != digest(Path(name)):
            raise ValueError("different followup")
    for k, x in probe["actors"].items():
        if x["actor"] != stamp(k) or x["data"] != r["files"][k]:
            raise ValueError("followup drift")
    for k in ("fixed", "full"):
        row = load("-" + k + "-receipts")
        if (
            row["actor"] != stamp(k)
            or row["data"] != r["files"][k]
            or any(
                row[f] != digest(Path(name))
                for f, name in {
                    "panel": "results/graph15.json",
                    "source": "g101_cases.py",
                    "funding": "g98_cases.py",
                    "observer": "g95_cases.py",
                    "reader": "g94_cases.py",
                    "effects": "g88_chain.py",
                    "contrast": "g94_burst.py",
                    "tracker": "g91_receipts.py",
                }.items()
            )
        ):
            raise ValueError("receipt drift")
    for label in ("wins", "repeat"):
        if load("-" + label)["source"] != digest(Path(f"g101_{label}.py")):
            raise ValueError("changed diagnostic")
    victories = load("-wins")["verified"]
    if (
        len(victories)
        != sum(
            cell["sums"]["won"]
            for h in ("Ironclad", "Silent")
            for cell in r[h]["cells"].values()
        )
        or load("-repeat")["wins"] != digest(root / "graph101-wins.json")
        or len(load("-repeat")["check"]) != len(victories)
    ):
        raise ValueError("winning replay missing")
    return [root / "graph97-navigation.json"] + [
        root / f"graph101-{s}.json"
        for s in (
            "followup",
            "dev",
            "intervention",
            "hard",
            "validation",
            "wins",
            "repeat",
            "fixed-receipts",
            "full-receipts",
        )
    ]


if __name__ == "__main__":
    archive(
        g101_eval,
        101,
        GUIDE,
        extra=[*check(), *sorted(Path(".").glob("g101_*.py")), "test_graph101.py"],
        binary=BIN,
    )
