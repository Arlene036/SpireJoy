"""Verify self-trained ancestors, paired rollouts, exported tensors and replay a local ZIP."""

import json
from pathlib import Path

import torch

import g124_lineage
import g129_guard as control
import g129_play as study
from g26_eval import identity
from g54_release import archive
from g76_train import read_net
from g111_release import verify
from g122_runner import BIN
from g129_bank import PARENT
from g129_events import report as evidence
from g129_report import result
from g129_train import PRIVATE, locks
from v8_collect import digest

GUIDE = """# Scratch 129 · 离线研究包

适用于 Apple Silicon macOS。解压后在所在目录运行，不会连接游戏。保存详细轨迹时请指定新文件名。

~~~sh
chmod +x horizon54
uv run --no-project python play.py Ironclad 311100000 --model binary
uv run --no-project python play.py Ironclad 311100000 --model practice
uv run --no-project python play.py Silent 311100000 --model parent
uv run --no-project python play.py Silent 311100000 --model anchored
uv run --no-project python play.py Silent 311100000 --model survival
uv run --no-project python play.py Silent 311100000 --model guard
uv run --no-project python play.py Silent 311100000 --model joint --trace trace.json
~~~

binary 与 practice 分别为纯胜负与两阶段的从零训练对照。parent 来自本项目的两阶段训练及后续自对局。survival 和 joint 用相同的早期分叉局面训练构筑、战斗两个模块。前者只看推进与胜负，后者还看联动。anchored 用与 joint 相同的联动得分，沿用旧策略概率加权。guard 在 joint 的战斗目标上加入搜索前的分布约束。complete_j 是整局实战规则均分。仅供离线研究。
"""


def load(tag):
    return json.loads(result(tag).read_text())


def check_weights():
    log = load("-training")
    if log["inputs"] != locks():
        raise ValueError("changed inputs")
    lineage = json.loads(Path("results/graph124-lineage.json").read_text())
    if g124_lineage.report() != lineage:
        raise ValueError("unverified random origin or training history")
    for k in study.REF:
        if identity(study.folder(study.ARMS[k])) != lineage[k]["final"]:
            raise ValueError("control drift")
    previous = json.loads(Path("results/graph128-training.json").read_text())[
        "artifacts"
    ]["joint"]
    if (
        identity(PARENT) != previous["weights"]
        or digest(PARENT / "scratch.pt") != previous["tensor"]
    ):
        raise ValueError("parent drift")
    if set(log["artifacts"]) != set(study.NEW):
        raise ValueError("missing actor")
    base = read_net(PARENT)
    for k, item in log["artifacts"].items():
        dest = study.folder(study.ARMS[k])
        net = read_net(dest)
        if (
            digest(dest / "scratch.pt") != item["tensor"]
            or identity(dest) != item["weights"]
        ):
            raise ValueError("changed model")
        changed = {}
        for n, y in net.state_dict().items():
            if not torch.equal(y, base.state_dict()[n]):
                (scope,) = [
                    key for key, prefix in PRIVATE.items() if n.startswith(prefix)
                ]
                changed[scope] = changed.get(scope, 0) + 1
        if changed != item["changed"] or set(changed) != set(PRIVATE):
            raise ValueError("wrong training scope")


def main():
    torch.set_num_threads(1)
    check_weights()
    r = load("")
    verify(r["code"])
    verify(r["analyses"])
    verify(load("-graph")["files"])
    scale = load("-scale")
    verify(scale["source"])
    if any(scale[k]["records"] != r["files"][k] for k in ("parent", *study.TRAINED)):
        raise ValueError("different rule score sample")
    verify(load("-startup")["source"])
    verify(load("-diagnostics")["source"])
    opportunities = load("-opportunity")
    verify(opportunities["code"])
    if any(
        opportunities[k]["records"] != r["files"][k] for k in ("parent", *study.NEW)
    ):
        raise ValueError("changed opportunity sample")
    verify(load("-audit")["dependencies"])
    for tag, code in r["tables"].items():
        if digest(result("-" + tag.removesuffix("_table"))) != code:
            raise ValueError(tag)
    if evidence() != load("-events"):
        raise ValueError("unmatched diagnostic")
    extra = load("-guard")
    verify(extra["source"])
    trained = load("-guard-train")
    verify(trained["source"])
    with control.scope():
        if study.stamp("guard") != extra["parity"]["actor"]:
            raise ValueError("changed guard")
        root = study.folder(study.ARMS["guard"])
        if (
            identity(root) != trained["weights"]
            or digest(root / "scratch.pt") != trained["tensor"]
        ):
            raise ValueError("guard export mismatch")
        checkpoints = {
            "guard": (
                *study.settings("guard", "Silent", study.TEST[0], False),
                study.read("guard"),
            )
        }
    archive(
        checkpoints=checkpoints,
        study=study,
        version=129,
        guide=GUIDE,
        primary="joint",
        binary=BIN,
        extra=[
            "GRAPH129_GUARD.md",
            "joyrm/post127.py",
            "joyrm/frontier126.py",
            "joyrm/sequence125.py",
            "joyrm/streak124.py",
            *[
                result("-" + k)
                for k in (
                    "training",
                    "diagnostics",
                    "guard",
                    "guard-train",
                    "startup",
                    "scale",
                    "graph",
                    "events",
                    "opportunity",
                )
            ],
        ],
    )


if __name__ == "__main__":
    main()
