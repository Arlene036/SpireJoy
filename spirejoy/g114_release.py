"""Fail closed on stale analyses and verify both heroes from the extracted archive."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import g114_play as suite
from g26_eval import HEROES
from g54_release import archive
from g101_runner import BIN
from g111_release import verify
from g113_bank import path
from g114_decisions import report as decisions
from g114_panel import report
from g114_recheck import REPS, STREAM, summary
from g114_stages import checkpoints
from g114_stages import report as stages
from g114_transfer import report as transfer
from g114_winlog import markdown
from v8_collect import digest

GUIDE = """# Scratch 114 · 离线研究包

适用于 Apple Silicon macOS。解压后在目录内运行。记录轨迹时请指定新的文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 276100000 --model binary
uv run --no-project python play.py Silent 276100000 --model practice
uv run --no-project python play.py Silent 276100000 --model control
uv run --no-project python play.py Ironclad 276100000 --model local
uv run --no-project python play.py Silent 276100000 --model full --trace example.json
~~~

win64 与 joy64 来自随机起点，前 64 批分别用通关与爽感。binary、practice 为第 128 批纯胜负和两阶段策略。parent 是三组共同的第 152 批起点。control 为 Fork。local 为 Focus。full 为 Confirm。后三者均为第 176 批。_net 后缀关闭战斗搜索。off 和 boost 在 full 上关闭或放大图谱。save_focus、saving 分别对 local、full 调整战斗温度和药水试算。

模型仅供研究。complete_j 是规则评分，不能当作真人判断。不会替换游戏助手。
"""


def result(tag=""):
    return Path(f"results/graph114{tag}.json")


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
        train["bank"] != digest(path("train"))
        or train["replication"] != digest(suite.BASE / "train.json")
        or t != transfer()
        or t["networks"] != {k: actors[k]["source"] for k in suite.CELLS}
    ):
        raise ValueError("changed fork comparison")
    for h, counts in train["corrections"][0]["pools"].items():
        if any(t["train"][h]["counts"][k + "_hands"] != n for k, n in counts.items()):
            raise ValueError("mismatched hands")
    q = load("-opportunities")
    if q["graph"] != digest(Path("knowledge/graph.json")):
        raise ValueError("inconsistent graph")
    if (
        q["wrapper"] != digest(Path("g114_opportunities.py"))
        or q["source"] != digest(Path("g112_opportunities.py"))
        or q["reader"] != digest(Path("g91_receipts.py"))
    ):
        raise ValueError("changed diagnostic")
    for k in suite.CELLS:
        receipts = load(f"-{k}-receipts")["heroes"]["Silent"]
        if q["actors"][k]["data"] != r["files"][k] or any(
            a["runs"] != receipts[t]["runs"] or a["played"] != receipts[t]["used"]
            for t, a in q["actors"][k]["counts"].items()
        ):
            raise ValueError("unmatched usage")
    if decisions() != load("-decisions"):
        raise ValueError("changed draft forks")
    recheck = load("-recheck")
    if (
        recheck["source"] != digest(result("-transfer"))
        or recheck["actors"] != {k: actors[k]["source"] for k in ("local", "full")}
        or recheck["stream"] != STREAM
        or recheck["repeats"] != REPS
    ):
        raise ValueError("changed recheck inputs")
    for h in HEROES:
        rows = []
        for hero, seed, index, a, b, data in recheck["data"]:
            if hero != h:
                continue
            v = np.asarray(data)
            if a == b or v.shape != (REPS, 2, 2) or not ((0 <= v) & (v <= 1)).all():
                raise ValueError("invalid switched pair")
            rows.append((h, seed, index, v, 0, 1))
        count = t["hold"][h]["counts"]["raw_switches"]
        if len({r[:3] for r in rows}) != count or len(rows) != count:
            raise ValueError("missing action switch")
        stats = summary(rows)
        expected = recheck["heroes"][h]
        if stats != dict(expected, branches=stats["branches"]):
            raise ValueError("changed recheck results")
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
        wins["source"] != digest(Path("g114_repeat.py"))
        or wins["files"] != r["files"]
        or wins["verified"] != r["verified_wins"]
        or len(wins["verified"])
        != sum(v["sums"]["won"] for h in HEROES for v in r[h]["cells"].values())
    ):
        raise ValueError("inconsistent winners")


def main():
    check()
    if Path("GRAPH114_WINS.md").read_text() != markdown():
        raise ValueError("changed victory log")
    files = [
        *sorted(Path("results").glob("graph114*.json")),
        *sorted(Path(".").glob("g114_*.py")),
    ]
    defaults = {result(t) for t in ("", "-audit", "-usage", "-choices")}
    archive(
        suite,
        114,
        GUIDE,
        extra=[
            *(p for p in files if p not in defaults),
            "test_graph114.py",
            "GRAPH114_WINS.md",
            "joyrm/earned111.py",
            "results/graph103-origin.json",
        ],
        checkpoints=checkpoints(),
        binary=BIN,
    )
    package = suite.BASE / "Scratch114.zip"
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
