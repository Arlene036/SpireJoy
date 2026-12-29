"""Validate the G90 evidence and bundle the offline research actors."""

import json
from pathlib import Path

import g90_eval
from g54_release import archive
from g90_mix import BIN
from v8_collect import digest

GUIDE = """# Scratch 90 · 离线研究包

适用于 Apple Silicon 的 macOS。解压后在目录内运行。默认使用 full，不连接游戏。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Silent 222100000 --model full --trace example.json
uv run --no-project python play.py Ironclad 222100000 --model long
uv run --no-project python play.py Silent 222100000 --model matched
~~~

full 训练与推理都看四个后续回合并压缩搜索分差，long 看四回合并保留原分差。
prior 沿用对照权重。prior_long、prior_soft、prior_both 分别只在推理时启用延长、压缩及两者。
binary 是纯胜负训练，matched 用同一权重和 full 的搜索设置。base 是只用爽感的预训练。
old 对 full 恢复旧搜索。off 关闭图谱，boost 将其调至四倍。
net、long_net、prior_net 对相应权重关闭战斗搜索。search 保留 full 构筑和搜索，战斗网络打分置零。
complete_j 是终局规则评分。--trace 请使用新的文件名。
"""


def main():
    paths = {
        p.stem.removeprefix("graph90-"): p
        for p in Path("results").glob("graph90-*.json")
    }
    docs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    report = json.loads(Path("results/graph90.json").read_text())

    def check(x):
        if not x:
            raise ValueError("evidence mismatch")

    check(report["source"] == digest(Path("g90_report.py")))
    check(report["audit"] == digest(paths["audit"]))
    common = []
    for version, tag in [(88, "bank"), (88, "fights"), (89, "panel"), (89, "signal")]:
        p = Path(f"results/graph{version}-{tag}.json")
        check(report[tag] == digest(p))
        common.append(str(p))
    for k in (
        "conflict",
        "audit",
        "stop",
        "exam",
        "picks",
        "wins",
        "links",
        "transfer",
        "opportunities",
        "credit",
    ):
        check(docs[k]["source"] == digest(Path("g90_" + k + ".py")))
    for k in ("picks", "wins"):
        check(docs[k]["files"] == report["files"])
    for k in ("audit", "stop", "conflict"):
        check(docs[k]["panel"] == report["panel"])
    for k in ("exam", "stop", "conflict"):
        check(all(report["locks"][a] == v for a, v in docs[k]["actors"].items()))
    tr = docs["transfer"]
    check(tr["receipt"]["code"] == digest(Path("g90_recheck.py")))
    check(
        tr["records"]
        == docs["links"]["records"]
        == digest(g90_eval.BASE / "recheck.json")
    )
    check(docs["links"]["model"] == report["locks"]["prior"])
    check(all(report["locks"][k] == v for k, v in tr["models"].items()))
    for k, v in docs["credit"]["actors"].items():
        check(v["log"] == report["training"][k]["log"])
    check(
        docs["effect"]["actor_records"]
        == docs["conflict"]["full_data"]
        == report["files"]["full"]
    )
    check(docs["conflict"]["data"] == report["files"]["prior"])
    for k in ("full", "prior", "matched"):
        proof, cases = docs[k + "-proof"], docs[k + "-cases"]
        check(proof["source"] == digest(Path("g90_proof.py")))
        check(proof["data"] == cases["source"] == report["files"][k])
        check(proof["actor"] == report["locks"][k])
        check(proof["trace_code"] == digest(Path("g87_trace.py")))
        check(proof["refund"]["code"] == digest(Path("g88_chain.py")))
        check(cases["code"] == digest(Path("g90_cases.py")))
        check(cases["graph"] == digest(Path("knowledge/graph.json")))
    menus = docs["opportunities"]
    check(menus["actor"] == report["locks"]["full"])
    check(menus["records"] == report["files"]["full"])
    check(menus["sampler"] == digest(Path("g90_audit.py")))
    extra = [
        str(p)
        for k, p in sorted(paths.items())
        if k not in {"audit", "usage", "choices"}
    ]
    archive(
        g90_eval,
        90,
        GUIDE,
        [
            *extra,
            *common,
            "g89_policy.py",
            "g89_collect.py",
            *(str(p) for p in sorted(Path(".").glob("g90_*.py"))),
        ],
        binary=BIN,
    )


if __name__ == "__main__":
    main()
