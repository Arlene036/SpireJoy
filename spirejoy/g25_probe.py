"""Fixed-state graph intervention, initial preference retention and viewer."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g22_probe as probe
from g7_view import page
from g15_probe import panel
from g21_collect import BASE, write
from g24_probe import retain
from g24_run import OUT as PREV
from g25_run import ACTORS, OUT, ROLES, relation


def score(meta, menus, *, controls):
    # Reuse the archived probe's lead and reference slots only inside the adapter.
    aliases = {"guide": "credit", "standard": "guide", "win": "win", "soft": "soft"}
    actors = {k: (BASE if v == "soft" else ACTORS[v]) for k, v in aliases.items()}
    actors.update(off=ACTORS["credit"], heavy=ACTORS["credit"])

    def config(k):
        cfg = relation("credit" if k in ("off", "heavy", "soft") else aliases[k])
        if k == "off":
            return {**cfg, "gain": 0.0, "scale": 0.0, "lambda": 0.0}
        if k == "heavy":
            return {**cfg, "lambda": 2 * cfg["lambda"]}
        return cfg

    with patch.multiple(probe, ACTORS=actors, relation=config):
        results = probe.score(meta, menus, controls=controls)
    return {rename(k): v for k, v in results.items()}


def rename(k):
    return k.replace("guide", "credit").replace("standard", "guide")


def build_html():
    lines = Path("knowledge/compare22.html").read_text().splitlines()
    lines[8] = "<h1>第一手是否学到了后续收益？</h1>"
    lines[9] = (
        "<p>941 个固定奖励局面。三组使用相同开局、图谱和分叉。"
        "Graph 25 把后续选牌的平均效用计入第一手，Graph 24 只在原路线都获胜时比较质量。"
        "纯胜负只看通关。关图和加倍仅改变推理。数值表示相对排序。</p>"
    )
    template = rename("\n".join(lines))
    for src, dest in (
        ("GRAPH 22", "GRAPH 25"),
        ("胜局分位奖励", "Graph 25"),
        ("原规则奖励", "Graph 24"),
        ("分位组", "Graph 25"),
        ("原规则组", "Graph 24"),
    ):
        template = template.replace(src, dest)
    html = OUT / "compare25.html"
    html.write_text(template)
    page(OUT, html, extra=False)


def main():
    import torch

    torch.set_num_threads(2)

    def pairs(p):
        return [(rename(a), rename(b)) for a, b in p]

    panel(
        score=score,
        tests=pairs(probe.TESTS),
        folder=OUT,
        edition=25,
        controls=pairs(probe.CONTROLS),
    )
    data = dict(np.load(OUT / "fixed.npz"))
    old = dict(np.load(PREV / "fixed.npz"))
    for k, v in (
        ("guide", "guide"),
        ("guideOff", "off"),
        ("win", "win"),
        ("winOff", "winOff"),
        ("soft", "soft"),
        ("softOff", "softOff"),
    ):
        if not np.allclose(data[k], old[v], rtol=0, atol=1e-4):
            raise ValueError("fixed controls moved")
    build_html()
    rows = json.JSONDecoder().raw_decode(
        (OUT / "menus.html").read_text().split("const rows=", 1)[1]
    )[0]
    if not all(
        np.array_equal([r["actors"][k] for r in rows], v) for k, v in data.items()
    ):
        raise ValueError("stale browser values")
    result = {"all": retain(data)}
    for h, hero in enumerate(ROLES):
        mask = np.array([r["hero"] == h for r in rows])
        result[hero] = retain({k: v[mask] for k, v in data.items()})
    write(Path("results/graph25-retention.json"), result)


if __name__ == "__main__":
    main()
