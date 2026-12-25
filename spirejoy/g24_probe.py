"""Evaluate 941 fixed public draft menus. Sampling and fitting never call this file."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g22_probe as base
from g7_view import page
from g15_probe import panel
from g21_collect import write
from g23_run import BASE
from g23_run import relation as previous
from g24_run import ACTORS, OUT, relation


def rename(name):
    return name.replace("standard", "random")


def score(meta, menus, *, controls):
    # Reuse the interventions with the matched random control in slot three.
    model = {k.replace("random", "standard"): v for k, v in ACTORS.items()}
    model["soft"] = BASE
    with patch.multiple(
        base,
        ACTORS=model,
        relation=lambda k: previous(k) if k == "soft" else relation(rename(k)),
    ):
        values = base.score(meta, menus, controls=controls)
    return {rename(k): v for k, v in values.items()}


def html():
    view = Path("knowledge/compare22.html").read_text().splitlines()
    view[8] = "<h1>抓牌后，在哪一步继续尝试？</h1>"
    view[9] = (
        "<p>941 个固定局面，比较同一起点的模型。图谱组用卡牌关系选出一个后续菜单，随机组在同等数量的选项中随机选取菜单。"
        "两组都在选中的菜单试遍全部合法动作。两种训练都更新构筑和战斗。"
        "两组使用相同的爽感奖励，纯胜负对照也由图谱选位置。关图和加倍只改变推理。表格分数表示排序偏好。</p>"
    )
    s = rename("\n".join(view))
    for old, new in (
        ("GRAPH 22", "GRAPH 24"),
        ("胜局分位奖励", "图谱选位置"),
        ("原规则奖励", "随机选位置"),
        ("原规则组", "随机选位置组"),
        ("分位组", "图谱选位置组"),
    ):
        s = s.replace(old, new)
    s = s.replace(
        '<option value="guide-win">',
        '<option value="guide-broad">图谱选位置 与 Graph 23</option><option value="guide-win">',
    ).replace("const lines=[", 'const lines=[["broad","Graph 23"],')
    if "原规则" in s or "分位" in s or "__DATA__" not in s:
        raise ValueError("stale view")
    dest = OUT / "compare24.html"
    dest.write_text(s)
    page(OUT, dest, extra=False)


def main():
    import torch

    torch.set_num_threads(2)

    def updated(rows):
        return [(rename(a), rename(b)) for a, b in rows]

    panel(
        score=score,
        tests=updated(base.TESTS) + [("guide", "broad")],
        folder=OUT,
        edition=24,
        controls=updated(base.CONTROLS),
    )
    result = json.loads(Path("results/graph24-probe.json").read_text())
    write(
        OUT / "menu-audit.json",
        {
            h: {k: r["changed"] for k, r in t["moves"].items()}
            for h, t in result.items()
        },
    )
    html()
    retention()
    gaps()


def gaps():
    """Direct-only flips, network vetoes and rescues on fully mapped menus."""
    from g21_gaps import audit

    matrix = dict(np.load(OUT / "fixed.npz"))
    arms = {"guide": "off", "random": "randomOff", "win": "winOff", "soft": "softOff"}
    for k, other in arms.items():
        if np.any((matrix[k].argmax(1) == 3) != (matrix[other].argmax(1) == 3)):
            raise ValueError("unexpected skip flip")
    evidence = audit(matrix, arms, relation("guide")["lambda"])
    write(Path("results/graph24-gaps.json"), evidence)


def retain(table):
    pre, base = table["soft"].argmax(1), table["softOff"].argmax(1)
    mask = pre != base
    if not mask.any():
        raise ValueError("empty panel")
    result = {}
    i = np.where(mask)[0]
    win = table["winOff"].argmax(1)
    for k, v in table.items():
        c = v.argmax(1)
        result[k] = {
            "graph_top": int((c[i] == pre[i]).sum()),
            "base_top": int((c[i] == base[i]).sum()),
            "graph_top2": int(
                (np.argsort(v[i], axis=1)[:, -2:] == pre[i, None]).any(1).sum()
            ),
            "unique_vs_win_off": int(((c[i] == pre[i]) & (win[i] != pre[i])).sum()),
            "mean_gap": float((v[i, pre[i]] - v[i, base[i]]).mean()),
        }
    return {"n": len(i), "total": len(mask), "scores": result}


def retention():
    from g21_collect import ROLES
    from g23_run import OUT as parent

    table = dict(np.load(OUT / "fixed.npz"))
    old = dict(np.load(parent / "fixed.npz"))
    for a, b in [("broad", "guide"), ("soft", "soft"), ("softOff", "softOff")]:
        if not np.allclose(table[a], old[b], rtol=0, atol=0.0001):
            raise ValueError("different starting controls")
    rows = json.JSONDecoder().raw_decode(
        (OUT / "menus.html").read_text().split("const rows=", 1)[1]
    )[0]
    if not all(
        np.array_equal([r["actors"][k] for r in rows], v) for k, v in table.items()
    ):
        raise ValueError("view mismatch")
    data = {"all": retain(table)}
    for h, hero in enumerate(ROLES):
        mask = np.array([r["hero"] == h for r in rows])
        data[hero] = retain({k: v[mask] for k, v in table.items()})
    write(Path("results/graph24-retention.json"), data)


if __name__ == "__main__":
    main()
