"""Evaluate 941 fixed public draft menus. Sampling and fitting never call this file."""

import json
from pathlib import Path
from unittest.mock import patch

import g22_probe as base
from g7_view import page
from g15_probe import panel
from g21_collect import write
from g23_run import ACTORS, OUT, relation


def rename(name):
    return name.replace("standard", "joint")


def score(meta, menus, *, controls):
    # Reuse the interventions with the matched joint control in slot three.
    model = {k.replace("joint", "standard"): v for k, v in ACTORS.items()}
    with patch.multiple(base, ACTORS=model, relation=lambda k: relation(rename(k))):
        values = base.score(meta, menus, controls=controls)
    return {rename(k): v for k, v in values.items()}


def html():
    view = Path("knowledge/compare22.html").read_text().splitlines()
    view[8] = "<h1>拿到同样的牌，后续怎么练？</h1>"
    view[9] = (
        "<p>941 个固定局面，比较同一起点的三个模型。分开探索时，一侧尝试新动作，另一侧按首选执行。"
        "同时探索时，两侧都可以尝试新动作。两种训练都更新构筑和战斗。"
        "两组使用相同的爽感奖励，纯胜负对照也分开探索。关图和加倍只改变推理。表格分数表示排序偏好。</p>"
    )
    s = rename("\n".join(view))
    for old, new in (
        ("GRAPH 22", "GRAPH 23"),
        ("胜局分位奖励", "分开探索"),
        ("原规则奖励", "同时探索"),
        ("原规则组", "同时探索组"),
        ("分位组", "分开探索组"),
    ):
        s = s.replace(old, new)
    if "原规则" in s or "分位" in s or "__DATA__" not in s:
        raise ValueError("stale view")
    dest = OUT / "compare23.html"
    dest.write_text(s)
    page(OUT, dest, extra=False)


def main():
    import torch

    torch.set_num_threads(2)

    def updated(rows):
        return [(rename(a), rename(b)) for a, b in rows]

    panel(
        score=score,
        tests=updated(base.TESTS),
        folder=OUT,
        edition=23,
        controls=updated(base.CONTROLS),
    )
    result = json.loads(Path("results/graph23-probe.json").read_text())
    write(
        OUT / "menu-audit.json",
        {
            h: {k: r["changed"] for k, r in t["moves"].items()}
            for h, t in result.items()
        },
    )
    html()


if __name__ == "__main__":
    main()
