"""Bundle only checked self-trained actors and verify extracted replays."""

import json
from pathlib import Path

import g100_eval
import g100_matched as control
from g54_release import archive
from g98_play import BIN
from g100_play import stamp
from v8_collect import digest

GUIDE = """# Scratch 100 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在当前目录运行。默认 full。无需连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 245100000
uv run --no-project python play.py Silent 245100000 --model binary
uv run --no-project python play.py Silent 245100000 --model terminal
uv run --no-project python play.py Silent 245100000 --model full --trace example.json
~~~

win64、joy64 对应随机起点的纯胜负、纯爽感预训练。binary、practice 训练至 128 批。
warm_control 首阶段仅通关，第二阶段和 practice 使用相同的训练设置。
fixed 使用 24 批联合追加更新。terminal、soon、full 同期追加抓牌和战斗同状态排序，分别看整局、下一场和接下来三场。
off 和 boost 修改 full 的图谱强度。cold、chill 分别降低 fixed、full 的战斗采样温度。
short_base 和 short 在这两个低温版本上将搜索的未来折扣从 0.65 降至 0.40。
以 _net 结尾的配置移除战斗搜索。每种配置对应的权重和推理设置见 actors.json。
complete_j 是规则代理分。可用 --trace 保留本次模拟的完整记录。无实战部署。
"""


def check():
    root = Path("results")

    def load(tag=""):
        return json.loads((root / ("graph100" + tag + ".json")).read_text())

    r = load()
    if r["source"] != digest(Path("g100_report.py")) or any(
        digest(Path(k)) != v for k, v in r["analyses"].items()
    ):
        raise ValueError("changed report")
    for tag, key in (
        ("probes", "probes"),
        ("audit", "audit"),
        ("choices", "picks"),
    ):
        if digest(root / f"graph100-{tag}.json") != r[key]:
            raise ValueError("changed analysis")
    for tag in ("probes", "audit"):
        info = load("-" + tag)
        if info["source"] != digest(Path(f"g100_{tag}.py")) or any(
            digest(Path(k)) != v for k, v in info["dependencies"].items()
        ):
            raise ValueError("changed computation")
    if digest(root / "graph97-navigation.json") != r["navigation"]:
        raise ValueError("changed navigation")
    evidence = load("-probes")
    if any(stamp(k) != v for k, v in evidence["actors"].items()) or evidence[
        "index"
    ] != digest(Path("runs/g100/roots.jsonl")):
        raise ValueError("changed fork evidence")
    probe = load("-followup")
    if probe["source"] != digest(Path("g100_followup.py")):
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
    for k in ("fixed", "terminal", "full"):
        row = load("-" + k + "-receipts")
        if (
            row["actor"] != stamp(k)
            or row["data"] != r["files"][k]
            or any(
                row[f] != digest(Path(name))
                for f, name in {
                    "panel": "results/graph15.json",
                    "source": "g100_cases.py",
                    "observer": "g95_cases.py",
                    "reader": "g94_cases.py",
                    "effects": "g88_chain.py",
                    "contrast": "g94_burst.py",
                    "tracker": "g91_receipts.py",
                }.items()
            )
        ):
            raise ValueError("receipt drift")
    check_stage = load("-stage")
    if (
        check_stage["data"] != digest(g100_eval.file(control.NAME))
        or check_stage["reference"] != r["files"]["practice"]
        or check_stage["audit"]["actor"] != control.stamp(control.NAME)
    ):
        raise ValueError("stage control changed")
    for label in ("wins", "repeat", "stage", "external", "graph", "fit"):
        if load("-" + label)["source"] != digest(Path(f"g100_{label}.py")):
            raise ValueError("changed diagnostic")
    outside = load("-external")
    if (
        outside["fresh"] != digest(Path("runs/g100/fresh.jsonl"))
        or outside["features"] != evidence["source"]
        or any(stamp(k) != v for k, v in outside["policies"].items())
    ):
        raise ValueError("new prefixes changed")
    fit = load("-fit")
    if (
        fit["train"] != evidence["index"]
        or fit["external"] != outside["fresh"]
        or any(v != stamp(k) for k, v in fit["actors"].items())
    ):
        raise ValueError("pair loss evidence changed")
    graph = load("-graph")
    if graph["prefixes"] != outside["fresh"] or graph["actors"] != outside["policies"]:
        raise ValueError("invalid graph outcomes")
    victories = load("-wins")["verified"]
    if (
        len(victories)
        != sum(
            cell["sums"]["won"]
            for h in ("Ironclad", "Silent")
            for cell in r[h]["cells"].values()
        )
        or load("-repeat")["wins"] != digest(root / "graph100-wins.json")
        or len(load("-repeat")["check"]) != len(victories)
    ):
        raise ValueError("winning replay missing")
    return [root / "graph97-navigation.json"] + [
        root / f"graph100-{s}.json"
        for s in (
            "probes",
            "followup",
            "stage",
            "external",
            "fit",
            "graph",
            "wins",
            "repeat",
            "fixed-receipts",
            "terminal-receipts",
            "full-receipts",
        )
    ]


if __name__ == "__main__":
    archive(
        g100_eval,
        100,
        GUIDE,
        extra=[*check(), *sorted(Path(".").glob("g100_*.py")), "test_graph100.py"],
        binary=BIN,
        checkpoints=control.checkpoint(),
    )
