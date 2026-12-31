"""Fail closed on stale analyses and verify both heroes from the extracted archive."""

import json
from pathlib import Path
from zipfile import ZipFile

import g112_play as suite
from g26_eval import HEROES
from g54_release import archive
from g101_runner import BIN
from g111_release import verify
from g112_entries import path
from g112_panel import report
from g112_stages import checkpoints
from g112_stages import report as stages
from v8_collect import digest

GUIDE = """# Scratch 112 · 离线研究包

适用于 Apple Silicon macOS。解压后在目录内运行。记录轨迹时请指定新的文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 272100000 --model binary
uv run --no-project python play.py Silent 272100000 --model practice
uv run --no-project python play.py Silent 272100000 --model control
uv run --no-project python play.py Ironclad 272100000 --model local
uv run --no-project python play.py Silent 272100000 --model full --trace example.json
~~~

win64 与 joy64 来自随机起点，前 64 批分别用通关与爽感。binary、practice 为第 128 批纯胜负和两阶段策略。parent 是三组共同的第 152 批起点。control 为 Blend。local 为 Focus。full 为 Split。后三者均为第 176 批。_net 后缀关闭战斗搜索。off 和 boost 在 full 上关闭或放大图谱。build 与 combat 分别只替换 control 的构筑、战斗部分为 full 的对应部分。save_old、save_focus、saving 分别对 control、local、full 调整战斗温度和药水试算。

模型仅供研究。complete_j 是规则评分，不能当作真人判断。不会替换游戏助手。
"""


def result(tag=""):
    return Path(f"results/graph112{tag}.json")


def load(tag=""):
    return json.loads(result(tag).read_text())


def check():
    r = load()
    actors = {k: suite.stamp(k) for k in suite.ARMS}
    if r["locks"] != actors or set(r["files"]) != set(actors):
        raise ValueError("changed actors")
    for key in ("code", "analyses"):
        verify(r[key])
    for tag, key in [
        ("-audit", "audit"),
        ("-training", "training"),
        ("-choices", "picks"),
    ]:
        if digest(result(tag)) != r[key]:
            raise ValueError("stale analysis")
    for k in suite.CELLS:
        a = load(f"-{k}-receipts")
        verify(a["dependencies"])
        if (
            a["actor"] != actors[k]
            or a["data"] != r["files"][k]
            or a["source"] != digest(Path("g111_receipts.py"))
        ):
            raise ValueError("changed natural replay")
    train = load("-training")
    for u in train["training"].values():
        verify(u["files"])
    if train["reference"] != digest(Path("results/graph111-training.json")):
        raise ValueError("wrong source")
    if load("-entries") != report() or load("-stages") != stages():
        raise ValueError("changed comparisons")
    t = load("-transfer")
    if (
        t["data"] != digest(path("hold", "save_old"))
        or t["source"] != digest(Path("g112_transfer.py"))
        or t["networks"] != {k: actors[k]["source"] for k in suite.CELLS}
        or not 0 <= t["max_error"] < 5e-4
    ):
        raise ValueError("different teacher")
    comparison = load("-switch")
    if (
        comparison["reference"] != digest(result("-transfer"))
        or comparison["source"] != digest(Path("g112_switch.py"))
        or any(
            actors[k] != comparison["actors"][k]
            for k in ("full_net", "control_net", "save_old")
        )
    ):
        raise ValueError("changed switch experiment")
    q = load("-opportunities")
    if q["graph"] != digest(Path("knowledge/graph.json")):
        raise ValueError("inconsistent graph")
    if q["source"] != digest(Path("g112_opportunities.py")) or q["reader"] != digest(
        Path("g91_receipts.py")
    ):
        raise ValueError("changed diagnostic")
    for k in suite.CELLS:
        receipts = load(f"-{k}-receipts")["heroes"]["Silent"]
        if q["actors"][k]["data"] != r["files"][k] or any(
            a["runs"] != receipts[t]["runs"] or a["played"] != receipts[t]["used"]
            for t, a in q["actors"][k]["counts"].items()
        ):
            raise ValueError("unmatched usage")
    graph = load("-graph")
    verify(graph["files"])
    choices = load("-choices")
    for h, cards in graph["heroes"].items():
        for card, v in cards.items():
            a = choices[h]["fixed_full"]["cards"][card]
            if a["menus"] != v["menus"] or any(
                abs(v[k] / a["menus"] - a["mass"][i]) > 1e-7
                for i, k in enumerate(("without", "with_all"))
            ):
                raise ValueError("different graph decomposition")
    wins = load("-wins")
    verify(wins["dependencies"])
    if (
        wins["source"] != digest(Path("g112_repeat.py"))
        or wins["files"] != r["files"]
        or wins["verified"] != r["verified_wins"]
        or len(wins["verified"])
        != sum(v["sums"]["won"] for h in HEROES for v in r[h]["cells"].values())
    ):
        raise ValueError("inconsistent winners")


def main():
    check()
    files = [
        *sorted(Path("results").glob("graph112*.json")),
        *sorted(Path(".").glob("g112_*.py")),
    ]
    defaults = {result(t) for t in ("", "-audit", "-usage", "-choices")}
    archive(
        suite,
        112,
        GUIDE,
        extra=[
            *(p for p in files if p not in defaults),
            "test_graph112.py",
            "joyrm/earned111.py",
            "results/graph103-origin.json",
        ],
        checkpoints=checkpoints(),
        binary=BIN,
    )
    package = suite.BASE / "Scratch112.zip"
    with ZipFile(package) as z:
        if (
            z.testzip()
            or len(set(z.namelist())) != len(z.namelist())
            or set(json.loads(z.read("actors.json")))
            != set(suite.ARMS) | {"joy64", "win64"}
            or any(z.read(str(p)) != p.read_bytes() for p in files)
        ):
            raise ValueError("bad package")
    print("Verified", len(suite.ARMS) + 2, "actors", digest(package))


if __name__ == "__main__":
    main()
