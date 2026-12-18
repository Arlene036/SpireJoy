"""Local, searchable held-out menus with graph-free decisions as the default."""

import json
from pathlib import Path

import numpy as np

from g4_collect import ROOT
from kg_panel import fixed
from kg_run import GRAPH, ROLES
from kg_view import explain
from switch_review import display_menu

TITLES = {
    "edgeplain": "无图",
    "edgelink": "关系头",
    "edge3": "排序 ×3",
    "edge6": "排序 ×6",
    "edgecontext": "换牌组",
    "edgewin": "纯胜负",
    "edgefake": "乱序关系",
    "edgeperm": "乱序 ×6",
    "edgereverse": "反向对照",
}


def page():
    from v8_model import N

    actors = [np.load(ROOT / f"{k}.npy") for k in TITLES]
    info = {v["id"]: v for v in json.loads(GRAPH.read_text())["nodes"]}
    data = []
    for i, (h, _, floor, r, ordered, k) in enumerate(fixed()):
        deck, relics, offers = display_menu(r, N.C)
        if sum(deck.values()) != len(ordered):
            raise ValueError("lost deck instance")
        data.append(
            [
                ROLES.index(h),
                r["act"],
                floor,
                list(deck.items()),
                relics,
                offers,
                k.tolist(),
                [z[i].tolist() for z in actors],
                explain(ordered, r["opts"], k, info),
            ]
        )
    stats = json.loads((ROOT / "final.json").read_text())["arms"]
    for actor, z in zip(TITLES, actors, strict=True):
        count = sum(
            int(r[7][0].index(max(r[7][0])) != z[i].argmax())
            for i, r in enumerate(data)
        )
        if count != sum(t["changed"] for t in stats[actor]["vs_plain"].values()):
            raise ValueError("mismatched panel")
    html = Path("knowledge/menus.html").read_text()

    def replace(a, b):
        nonlocal html
        if a not in html:
            raise ValueError(a)
        html = html.replace(a, b)

    replace(
        '<button data-case="874">刀刃之舞与涂毒</button><button data-case="63">第二幕的铁斩波</button><button data-case="877">早有准备或预判</button>',
        '<button data-case="773">刀牌与精准</button><button data-case="494">早有准备落选</button><button data-case="439">放血与双重打击</button>',
    )
    replace("四组策略", "所有策略")
    replace("比较四套权重的原始首选", "比较无图训练和换牌组训练的原始首选")
    replace(
        "训练时则用温度 1.5 并精确保留跳过概率",
        "模拟训练的抓牌温度是 1.5。排序 ×3 和 ×6 的教师保留跳过概率，训练出的网络仍可能改选跳过",
    )
    replace("拿掉图谱，模型还会这么选吗？", "同一副牌，训练方式会改变选择吗？")
    replace("new Set(L.map(win)).size>1", "win(L[0])!==win(L[4])")
    replace("关图后有改选", "换牌组训练后改选")
    replace("图谱权重</th>", "训练方式</th>")
    replace(
        '训练 \'+(i===3?"3R":i)',
        "'+" + json.dumps(list(TITLES.values()), ensure_ascii=False) + "[i]",
    )
    replace("el('scale').value='3'", "el('scale').value='0'")
    replace(
        "每行是一套训练权重",
        "前五行展示无图、学习配合关系、两档排序训练和同一候选换牌组训练。后四行是对照组",
    )
    replace(
        "__DATA__",
        json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"),
    )
    (ROOT / "menus.html").write_text(html)
    for i, r in enumerate(data):
        w = np.argmax(r[7], axis=1)
        if w[0] != w[4] and max(w[0], w[4]) < 3 and r[6][w[0]] != r[6][w[4]]:
            print(i + 1, r[0], r[2], r[5], np.round(r[6], 2), list(w[:5]))


if __name__ == "__main__":
    page()
