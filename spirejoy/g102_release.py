"""Bundle only checked self-trained actors and verify extracted replays."""

import json
from pathlib import Path

import g102_eval
from g54_release import archive
from g101_runner import BIN
from g102_play import stamp
from v8_collect import digest

GUIDE = """# Scratch 102 · A10 离线研究包

适用于 Apple Silicon macOS。解压后在当前目录运行。默认 full。无需连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 252100000
uv run --no-project python play.py Silent 252100000 --model binary
uv run --no-project python play.py Silent 252100000 --model ordinary
uv run --no-project python play.py Ironclad 252100087 --model ordinary --trace rampage.json
uv run --no-project python play.py Ironclad 252100000 --model reserve
uv run --no-project python play.py Silent 252100000 --model full --trace example.json
~~~

rampage.json 示例中，第一幕首领战压缩到 8 张活牌，连续三回合打出同一张暴走。该局后来战败。请给 --trace 指定一个新文件名。

win64、joy64 对应随机起点的纯胜负、纯爽感预训练。binary、practice 训练至 128 批。
warm_control 首阶段仅通关，第二阶段和 practice 使用相同的训练设置。
ordinary、full、finish 的最后 24 批分别在普通战、难战和加入第三幕首领的战斗局面训练。fixed 为原始训练日程。
combat 使用 full 的战斗策略和 ordinary 的构筑策略，build 反向组合。以 _net 结尾的配置不使用战斗搜索。
cold、chill 分别降低 fixed、full 的战斗温度，reserve 和 saving 在此基础上分别改用按房间区分的药水成本。
off 和 boost 分别关闭、放大 full 的抓牌图谱。可用 --trace 查看模拟记录。complete_j 是规则代理分。未连接游戏。
"""


def check():
    root = Path("results")

    def load(tag=""):
        return json.loads((root / ("graph102" + tag + ".json")).read_text())

    r = load()
    if r["source"] != digest(Path("g102_report.py")) or any(
        digest(Path(k)) != v for k, v in r["analyses"].items()
    ):
        raise ValueError("changed report")
    for tag, key in (
        ("audit", "audit"),
        ("choices", "picks"),
    ):
        if digest(root / f"graph102-{tag}.json") != r[key]:
            raise ValueError("changed analysis")
    for tag in ("audit",):
        info = load("-" + tag)
        if info["source"] != digest(Path(f"g102_{tag}.py")) or any(
            digest(Path(k)) != v for k, v in info["dependencies"].items()
        ):
            raise ValueError("changed computation")
    if digest(root / "graph97-navigation.json") != r["navigation"]:
        raise ValueError("changed navigation")
    from g81_bank import BANK
    from g81_reach import OUT
    from g102_bank import INDEX

    menus = load("-probe")
    if (
        menus["source"] != digest(Path("g102_probe.py"))
        or menus["index"] != digest(INDEX)
        or any(digest(Path(k)) != v for k, v in menus["dependencies"].items())
        or any(stamp(k) != a for k, a in menus["actors"].items())
        or menus["groups"]["all"]["menus"] != 192
    ):
        raise ValueError("decision test drift")
    frontier = load("-frontier")
    if (
        frontier["source"] != digest(Path("g102_frontier.py"))
        or frontier["reader"] != digest(Path("g100_bank.py"))
        or frontier["actor"] != stamp("cold")
        or frontier["archives"] != [digest(p) for p in (BANK, OUT)]
    ):
        raise ValueError("changed late-game replay")
    ceiling = load("-ceiling")
    if (
        ceiling["source"] != digest(Path("g102_ceiling.py"))
        or ceiling["archives"] != frontier["archives"]
        or ceiling["actor"] != frontier["actor"]
        or len(ceiling["training_paths"]) != frontier["stats"]["both/1/0"]["menus"]
    ):
        raise ValueError("changed threshold audit")
    signal = load("-signal")
    align = load("-alignment")
    if (
        signal["source"] != digest(Path("g102_signal.py"))
        or signal["original"] != digest(root / "graph102-frontier.json")
        or signal["actor"] != frontier["actor"]
        or len(signal["checks"])
        != sum(
            v["won_split"]
            for k, v in frontier["stats"].items()
            if k.startswith("both/")
        )
        or align["source"] != digest(Path("g102_alignment.py"))
        or align["index"] != menus["index"]
        or align["reader"] != menus["dependencies"]["g101_validation.py"]
    ):
        raise ValueError("invalid independent check")
    probe = load("-followup")
    if probe["source"] != digest(Path("g102_followup.py")):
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
    for k in ("ordinary", "full", "finish"):
        row = load("-" + k + "-receipts")
        if (
            row["actor"] != stamp(k)
            or row["data"] != r["files"][k]
            or any(
                row[f] != digest(Path(name))
                for f, name in {
                    "panel": "results/graph15.json",
                    "source": "g102_cases.py",
                    "events": "g101_cases.py",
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
    cards = load("-instances")
    if cards["source"] != digest(Path("g102_instances.py")) or any(
        cards["actors"][k]["input"] != digest(root / f"graph102-{k}-receipts.json")
        for k in ("ordinary", "full", "finish")
    ):
        raise ValueError("changed instance audit")
    for label in ("wins", "repeat"):
        if load("-" + label)["source"] != digest(Path(f"g102_{label}.py")):
            raise ValueError("changed diagnostic")
    victories = load("-wins")["verified"]
    if (
        len(victories)
        != sum(
            cell["sums"]["won"]
            for h in ("Ironclad", "Silent")
            for cell in r[h]["cells"].values()
        )
        or load("-repeat")["wins"] != digest(root / "graph102-wins.json")
        or len(load("-repeat")["check"]) != len(victories)
    ):
        raise ValueError("winning replay missing")
    return [root / "graph97-navigation.json"] + [
        root / f"graph102-{s}.json"
        for s in (
            "followup",
            "probe",
            "frontier",
            "alignment",
            "instances",
            "ceiling",
            "signal",
            "wins",
            "repeat",
            "ordinary-receipts",
            "finish-receipts",
            "full-receipts",
        )
    ]


if __name__ == "__main__":
    archive(
        g102_eval,
        102,
        GUIDE,
        extra=[*check(), *sorted(Path(".").glob("g102_*.py")), "test_graph102.py"],
        binary=BIN,
    )
