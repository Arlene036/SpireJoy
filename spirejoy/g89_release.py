"""Bundle the audited scratch actors and reproduce the first opening per hero."""

import json
from pathlib import Path

import g89_eval
from g54_release import archive
from g74_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 89 · 本地研究包

适用于 Apple Silicon macOS。解压后在目录内运行，不连接游戏。默认 full。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 220100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 220100000 --model binary
uv run --no-project python play.py Silent 220100000 --model net
~~~

binary 只学整局胜负。base 是爽感预训练。dense 用战斗和选牌分叉学习。
self 增加自蒸馏，fade 逐步撤去部分训练局的搜索，full 还学习比较不同局面的停手价值。
dense_net、self_net、fade_net 和 net 分别关闭这四组的战斗搜索。
off 关闭图谱，boost 使用四倍权重。search 将战斗网络打分置零。这三组均保留 full 的构筑权重。
complete_j 是终局规则分。--trace 写出本局回放，请用新的文件名。所有模型都用于离线研究。
"""


def main():
    paths = {
        p.stem.removeprefix("graph89-"): p
        for p in Path("results").glob("graph89-*.json")
    }
    docs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    report = json.loads(Path("results/graph89.json").read_text())

    def checked(x):
        if not x:
            raise ValueError("experiment files do not match")

    checked(report["source"] == digest(Path("g89_report.py")))
    for k in ("audit", "panel", "signal"):
        checked(report[k] == digest(paths[k]))
    for k in ("bank", "fights"):
        checked(report[k] == digest(Path("results/graph88-" + k + ".json")))
    for k in (
        "conflict",
        "audit",
        "signal",
        "stop",
        "exam",
        "evolution",
        "wins",
        "picks",
    ):
        checked(docs[k]["source"] == digest(Path("g89_" + k + ".py")))
    for k in ("picks", "wins"):
        checked(docs[k]["files"] == report["files"])
    for k in ("audit", "signal"):
        checked(docs[k]["fights"] == report["fights"])
    for k in ("audit", "signal", "stop", "conflict"):
        checked(docs[k]["panel"] == report["panel"])
    for k in ("exam", "stop", "conflict"):
        checked(all(report["locks"][a] == v for a, v in docs[k]["actors"].items()))
    checked(docs["panel"]["source"]["code"] == digest(Path("g89_panel.py")))
    checked(docs["evolution"]["panel"] == report["fights"])
    checked(docs["effect"]["actor_records"] == report["files"]["full"])
    checked(docs["conflict"]["full_data"] == report["files"]["full"])
    checked(docs["conflict"]["data"] == report["files"]["fade"])
    for k in ("full", "binary", "dense"):
        proof = docs[k + "-proof"]
        cases = docs[k + "-cases"]
        checked(proof["source"] == digest(Path("g89_proof.py")))
        checked(proof["data"] == cases["source"] == report["files"][k])
        checked(proof["actor"] == report["locks"][k])
        checked(proof["trace_code"] == digest(Path("g87_trace.py")))
        checked(proof["refund"]["code"] == digest(Path("g88_chain.py")))
        checked(cases["code"] == digest(Path("g89_cases.py")))
        checked(cases["graph"] == digest(Path("knowledge/graph.json")))
    for a, steps in docs["evolution"]["actors"].items():
        checked(report["training"][a]["tensors"] == steps)
    for k in ("actions", "potion"):
        checked(docs[k]["source"] == digest(Path("g89_" + k + ".py")))
        checked(docs[k]["panel"] == report["fights"])
    for key, lock in docs["actions"]["actors"].items():
        checked(report["locks"][key] == lock)
    for step, entry in docs["potion"]["by_step"].items():
        for key, lock in entry["models"].items():
            checked(report["training"][key]["tensors"][step] == lock)
    menus = docs["opportunities"]
    checked(menus["source"] == digest(Path("g89_opportunities.py")))
    checked(menus["actor"] == report["locks"]["full"])
    checked(menus["records"] == report["files"]["full"])
    checked(menus["sampler"] == digest(Path("g89_audit.py")))
    extra = [
        str(p)
        for k, p in sorted(paths.items())
        if k not in {"audit", "usage", "choices"}
    ]
    archive(
        g89_eval,
        89,
        GUIDE,
        [
            *extra,
            "results/graph88-bank.json",
            "results/graph88-fights.json",
            "g89_policy.py",
            "g89_train.py",
            "g89_play.py",
            "g89_collect.py",
            "g89_stop.py",
            "g89_exam.py",
            "g89_actions.py",
            "g89_potion.py",
            "g89_opportunities.py",
            "g88_ablate.py",
            "g88_bank.py",
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
