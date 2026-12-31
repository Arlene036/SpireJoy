"""Bundle only checked self-trained actors and verify extracted replays."""

import json
from pathlib import Path

import g103_eval
from g54_release import archive
from g101_runner import BIN
from g103_play import home, stamp
from v8_collect import digest

GUIDE = """# Scratch 103 · 离线研究包

适用于 Apple Silicon macOS，在解压目录运行。默认 full 使用末段相邻两战评分训练。正式成绩仍用全战斗平均分。命令中的 example.json 请用新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 254100000
uv run --no-project python play.py Silent 254100000 --model full --trace example.json
uv run --no-project python g103_score.py example.json
uv run --no-project python play.py Silent 254100000 --model control
uv run --no-project python play.py Silent 254100000 --model binary
~~~

g103_score.py 可对同一条战斗记录复算三套分数和对应的追加阶段回报。old 对应 control，full 对应末三战里最佳相邻两战，peak 在所有战斗里选最佳相邻两战。三者的训练起点和日程相同。战斗结束前不调用评分器。
win64 和 joy64 为首阶段检查点。binary、practice、warm_control 训练到 128 批。fixed 使用另一组追加训练起点。combat 和 build 分别只替换 control 的战斗和构筑策略为 full。_net 关闭战斗搜索。reserve、stock 和 saving 分别调整 fixed、control 和 full 的战斗温度与药水试算。off、boost 将 full 的图谱强度调为零或四倍。所有配置都只做离线模拟。
"""


def check():
    root = Path("results")

    def load(tag=""):
        return json.loads((root / ("graph103" + tag + ".json")).read_text())

    r = load()
    if r["source"] != digest(Path("g103_report.py")) or any(
        digest(Path(k)) != v for k, v in r["analyses"].items()
    ):
        raise ValueError("changed report")
    for tag, key in (
        ("audit", "audit"),
        ("choices", "picks"),
    ):
        if digest(root / f"graph103-{tag}.json") != r[key]:
            raise ValueError("changed analysis")
    for tag in ("audit",):
        info = load("-" + tag)
        if info["source"] != digest(Path(f"g103_{tag}.py")) or any(
            digest(Path(k)) != v for k, v in info["dependencies"].items()
        ):
            raise ValueError("changed computation")
    if digest(root / "graph97-navigation.json") != r["navigation"]:
        raise ValueError("changed navigation")
    from g102_bank import INDEX

    menus = load("-probe")
    if (
        menus["source"] != digest(Path("g103_probe.py"))
        or menus["index"] != digest(INDEX)
        or any(digest(Path(k)) != v for k, v in menus["dependencies"].items())
        or any(stamp(k) != a for k, a in menus["actors"].items())
        or menus["groups"]["all"]["menus"] != 192
    ):
        raise ValueError("decision test drift")
    from g100_fresh import INDEX as draft

    for label in ("origin", "history", "draft", "counter"):
        if load("-" + label)["source"] != digest(Path(f"g103_{label}.py")):
            raise ValueError(label)
    start = load("-origin")
    if (
        start["changes"]["won"]
        or not start["changes"]["joy"]
        or not start["positive_control_steps"]
        or start["start"] != r["training"]["practice"]["weights"]["0"]
    ):
        raise ValueError("origin drift")
    h = load("-history")
    if (
        h["reference"] != digest(root / "graph102-ceiling.json")
        or len(h["paths"]) != 19
        or h["scorer"] != digest(Path("joyrm/paired103.py"))
    ):
        raise ValueError("history drift")
    for key, index, n in [("draft", draft, 128), ("counter", INDEX, 192)]:
        panel = load("-" + key)
        if (
            panel["index"] != digest(index)
            or panel["stats"]["both"]["menus"] != n
            or any(
                digest(Path(s)) != v for s, v in panel.get("dependencies", {}).items()
            )
            or any(stamp(k) != s for k, s in panel.get("actors", {}).items())
        ):
            raise ValueError("changed panel")
    if load("-counter")["scorer"] != h["scorer"]:
        raise ValueError("score mismatch")
    stopped = load("-stop")
    if (
        stopped["source"] != digest(Path("g103_stop.py"))
        or stopped["index"] != digest(draft)
        or any(stamp(k) != v for k, v in stopped["actors"].items())
    ):
        raise ValueError("skip panel drift")
    swap = load("-swap")
    if (
        swap["source"] != digest(Path("g103_swap.py"))
        or swap["reference"] != digest(root / "graph103-stop.json")
        or any(stamp(k) != v for k, v in swap["actors"].items())
    ):
        raise ValueError("changed weight swap")
    for k in ("full", "control"):
        credit = load("-credit-" + k)
        if (
            credit["source"] != digest(Path("g103_credit.py"))
            or credit["reference"] != digest(root / "graph103-stop.json")
            or credit["actor"] != stamp(k)
            or credit["training"] != digest(home(k) / "train.jsonl")
            or credit["matched_batches"] != 24
        ):
            raise ValueError("joint optimizer audit mismatch")
    late = load("-late")
    if late["source"] != digest(Path("g103_late.py")) or set(late["actors"]) != {
        "control",
        "full",
        "peak",
    }:
        raise ValueError("missing late diagnostic")
    for key, v in late["actors"].items():
        if v["source"] != digest(home(key) / "train.jsonl") or v["actor"] != stamp(key):
            raise ValueError("late mismatch")
    probe = load("-followup")
    if probe["source"] != digest(Path("g103_followup.py")):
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
    for k in ("control", "full", "peak"):
        row = load("-" + k + "-receipts")
        if (
            row["actor"] != stamp(k)
            or row["data"] != r["files"][k]
            or any(
                row[f] != digest(Path(name))
                for f, name in {
                    "panel": "results/graph15.json",
                    "source": "g103_cases.py",
                    "prior": "g102_cases.py",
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
    if cards["source"] != digest(Path("g103_instances.py")) or any(
        cards["actors"][k]["input"] != digest(root / f"graph103-{k}-receipts.json")
        for k in ("control", "full", "peak")
    ):
        raise ValueError("changed instance audit")
    for label in ("wins", "repeat"):
        if load("-" + label)["source"] != digest(Path(f"g103_{label}.py")):
            raise ValueError("changed diagnostic")
    victories = load("-wins")["verified"]
    if (
        len(victories)
        != sum(
            cell["sums"]["won"]
            for h in ("Ironclad", "Silent")
            for cell in r[h]["cells"].values()
        )
        or load("-repeat")["wins"] != digest(root / "graph103-wins.json")
        or len(load("-repeat")["check"]) != len(victories)
    ):
        raise ValueError("winning replay missing")
    return [root / "graph97-navigation.json"] + [
        root / f"graph103-{s}.json"
        for s in (
            "followup",
            "late",
            "stop",
            "swap",
            "credit-full",
            "credit-control",
            "probe",
            "origin",
            "counter",
            "instances",
            "history",
            "draft",
            "wins",
            "repeat",
            "control-receipts",
            "peak-receipts",
            "full-receipts",
        )
    ]


if __name__ == "__main__":
    archive(
        g103_eval,
        103,
        GUIDE,
        extra=[
            *check(),
            "joyrm/paired103.py",
            *sorted(Path(".").glob("g103_*.py")),
            "test_graph103.py",
        ],
        binary=BIN,
    )
