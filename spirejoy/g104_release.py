"""Check the full study and replay exported actors on both heroes."""

import json
from pathlib import Path

import g104_eval
import g104_temperature as temperature
from g54_release import archive
from g101_runner import BIN
from g104_play import CELLS, home, stamp
from v8_collect import digest

GUIDE = """# Scratch 104 · A10 离线研究包

适用于 Apple Silicon macOS。在解压目录中运行，轨迹请用新的文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 256100000
uv run --no-project python play.py Silent 256100000 --model full --trace example.json
uv run --no-project python play.py Silent 256100000 --model binary
uv run --no-project python play.py Ironclad 256100130 --model potions --trace victory.json
~~~

最后一条命令复现追加实验中的单个胜例。固定同一开局、改用 64 条其他策略随机流时，该配置通关 0 次。

默认 full 同时使用战斗专属蒸馏、第二幕筛选训练和战斗搜索。control 为共享蒸馏和常规训练，private 只改变蒸馏参数范围，hard 只改变第二幕抽样。后缀 _net 关闭战斗搜索。off 和 boost 调整 full 的图谱强度。stock 和 saving 调整 control 和 full 的战斗温度与药水试算。cold 和 potions 在 full 上分别只改温度或药水成本。binary 和 practice 是 128 批自训参照。complete_j 是规则代理评分。未接入游戏。
"""


def check():
    root = Path("results")

    def load(s=""):
        return json.loads((root / f"graph104{s}.json").read_text())

    r = load()
    extra = [root / "graph97-navigation.json", root / "graph103-origin.json"]
    if (
        digest(extra[0]) != r["navigation"]
        or r["source"] != digest(Path("g104_report.py"))
        or any(digest(Path(k)) != v for k, v in r["analyses"].items())
    ):
        raise ValueError("changed report")
    baseline = json.loads(extra[1].read_text())
    if (
        baseline["source"] != digest(Path("g103_origin.py"))
        or baseline["start"] != r["training"]["practice"]["weights"]["0"]
    ):
        raise ValueError("unverified initialization")
    from g102_bank import INDEX

    for name in (
        "audit",
        "rooms",
        "context",
        "late",
        "followup",
        *(k + "-receipts" for k in CELLS),
    ):
        info = load("-" + name)
        code = "cases" if name.endswith("receipts") else name
        if info["source"] != digest(Path(f"g104_{code}.py")) or any(
            digest(Path(k)) != v for k, v in info.get("dependencies", {}).items()
        ):
            raise ValueError(name)
        if code == "audit":
            if info["combat"]["index"] != digest(INDEX) or any(
                v["actor"] != stamp(k) for k, v in info["parity"].items()
            ):
                raise ValueError(name)
        elif code == "context":
            if info["files"] != {k: r["files"][k] for k in CELLS}:
                raise ValueError(name)
        elif code == "rooms":
            if info["data"] != r["files"]["stock"] or any(
                a != stamp(k) for k, a in info["actors"].items()
            ):
                raise ValueError(name)
        elif code == "cases":
            k = name.split("-")[0]
            if info["data"] != r["files"][k] or stamp(k) != info["actor"]:
                raise ValueError(name)
        else:
            if set(info["actors"]) != set(CELLS):
                raise ValueError(name)
            for k, v in info["actors"].items():
                if stamp(k) != v["actor"]:
                    raise ValueError(name)
                if code == "late":
                    if info["reader"] != digest(Path("g103_late.py")) or v[
                        "log"
                    ] != digest(home(k) / "train.jsonl"):
                        raise ValueError(k)
                elif v["data"] != r["files"][k]:
                    raise ValueError(k)
        if code != "audit":
            extra.append(root / f"graph104-{name}.json")
    if digest(root / "graph104-choices.json") != r["picks"]:
        raise ValueError("changed pick table")
    check = load("-temperature")
    if check["actors"] != temperature.checked() or any(
        digest(g104_eval.file(k)) != v for k, v in check["files"].items()
    ):
        raise ValueError("temperature ablation drift")
    if any(
        check["parity"][k]["actor"] != temperature.stamp(k) for k in temperature.EXTRA
    ):
        raise ValueError("unchecked settings")
    wins = load("-wins")
    count = sum(
        sum(item["sums"]["won"] for item in r[h]["cells"].values())
        + sum(check[h]["counts"][k]["won"] for k in temperature.EXTRA)
        for h in ("Ironclad", "Silent")
    )
    if (
        wins["source"] != digest(Path("g104_wins.py"))
        or wins["files"] != (r["files"] | check["files"])
        or any(digest(Path(k)) != v for k, v in wins["dependencies"].items())
        or len(wins["verified"]) != count
        or len(wins["reruns"]) != count * len(temperature.KEYS)
        or any(x["results"]["n"] != 64 for x in wins["reruns"])
        or {(x["hero"], x["opening"], x["key"]) for x in wins["reruns"]}
        != {
            (x["hero"], x["opening"], k)
            for x in wins["verified"]
            for k in temperature.KEYS
        }
    ):
        raise ValueError("winner replay drift")
    return [*extra, root / "graph104-temperature.json", root / "graph104-wins.json"]


if __name__ == "__main__":
    archive(
        g104_eval,
        104,
        GUIDE,
        extra=[*check(), *sorted(Path(".").glob("g104_*.py")), "test_graph104.py"],
        binary=BIN,
        checkpoints={
            k: (
                *temperature.settings(k, "Silent", g104_eval.TEST[0], False),
                temperature.read(k),
            )
            for k in temperature.EXTRA
        },
    )
