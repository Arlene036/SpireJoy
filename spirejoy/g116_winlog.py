"""Account for effective direct damage by turn, preserving distinct card instances."""

import json
from collections import Counter
from itertools import groupby

from g53_screen import execute
from joyrm.realized import timeline
from joyrm.settled30 import window
from v9_score import raw


def turns(b):
    events, plays = timeline(b)
    hits = Counter()
    for i, node, amount in raw(b, window(b, True), True)["ledger"]:
        if events[i][1][3][0] == "hit" and node in plays:
            hits[node] += amount
    out = []
    for turn, items in groupby(plays.values(), key=lambda p: p.turn):
        cards = [[p.key, p.uid, int(p.auto), hits[p.i]] for p in items]
        out.append(
            {"turn": turn, "actions": cards, "damage": sum(c[-1] for c in cards)}
        )
    return {"turns": out, "strength_peak": max(b["strength"], default=None)}


def supplement(record, result, settings):
    g = json.loads(
        execute(*settings(record["key"], record["hero"], record["opening"])).stdout
    )
    if (
        not g["won"]
        or g["practice"]
        or g["retry"]
        or g["restart62"]
        or len(g["deck"]) != record["size"]
    ):
        raise ValueError("not a natural victory")
    if Counter(k for k, _ in g["deck"]) != result["terminal_counts"]:
        raise ValueError("terminal summary changed")
    result["upgraded_counts"] = Counter(k for k, plus in g["deck"] if plus)
    bosses = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    for b, r in zip(
        [b for b in bosses if b["act"] == 3 and b["room"] == "boss"],
        result["late_hits"],
        strict=True,
    ):
        d = turns(b)
        counts = Counter()
        played = Counter()
        for t in d["turns"]:
            for k, _, _, amt in t["actions"]:
                counts[k] += amt
                played[k] += 1
        if (
            b["boss"] != r["encounter"]
            or counts != Counter(r["credited_hits"])
            or played != r["plays"]
        ):
            raise ValueError("unbalanced card outcomes")
        r.update(d)
    return result


def render(report, repeat, nodes):
    """A compact player-facing view. Never read by training or generation."""
    names = {n["id"]: n["name"] for n in nodes}

    def label(key):
        return names.get(key, names.get(key.removesuffix("_CARD"), key))

    rows = [
        "# Scratch 116 · 通关回放",
        "",
        "只展示从第一层自然通关的记录。末幕按回合列出出牌，# 后的数字是该战中的卡牌实例编号。星号表示自动打出。数字列累计出牌期间观察到的敌方实际生命损失，不含溢出或无法匹配的延迟伤害。被动效果可能与出牌同时生效，不能由此断言单张牌的因果贡献。图谱没有中文名时保留模拟器标识。",
        "",
    ]
    if not report["verified_wins"]:
        rows.extend(
            [
                "本轮所有整局评测均未通关。没有可展示的终局牌组，胜场内爽胜比例无定义。",
                "",
            ]
        )
    for win, d in zip(report["verified_wins"], report["winning_output"], strict=True):
        if any(win[k] != d[k] for k in ("key", "hero", "opening")):
            raise ValueError("unpaired replay")
        deck = Counter()
        for key, total in d["terminal_counts"].items():
            plus = d["upgraded_counts"].get(key, 0)
            if not 0 <= plus <= total:
                raise ValueError("invalid upgrade count")
            if total > plus:
                deck[label(key)] += total - plus
            if plus:
                deck[label(key) + "+"] += plus
        stages = " → ".join(f"{v:.3f}" for v in win["mean_by_act"])
        rows.extend(
            [
                f"## {win['hero']} · {win['key']} · {win['opening']}",
                "",
                f"全程 {win['actions']} 次决策，{win['encounters']} 场战斗。整局 J 为 {win['j']:.3f}，分幕为 {stages}。爽胜门槛为整局 0.70。",
                "",
                f"**终局 {win['size']} 张，商店删牌 {win['removals']} 次**",
                "",
                "、".join(a + (f" ×{v}" if v > 1 else "") for a, v in deck.items()),
                "",
            ]
        )
        for info, b in zip(win["final_bosses"], d["late_hits"], strict=True):
            rows.extend(
                [
                    f"### {info['boss']} · 单战 J = {info['j']:.3f}",
                    "",
                    f"观测力量峰值 {b['strength_peak']}，末次记录 {info['last_strength_sample']}。消耗事件 {info['burn_events']} 次，涉及原始牌 {info['burnt_originals']} 张。至少打出两次的原始牌 {info['played_twice']} 张。",
                    "",
                    "| 回合 | 按实际顺序出牌 | 有效伤害 |",
                    "| --- | --- | --- |",
                ]
            )
            for t in b["turns"]:
                order = " → ".join(
                    f"{label(k)}#{uid}" + ("＊" if auto else "")
                    for k, uid, auto, _ in t["actions"]
                )
                rows.append(f"| {t['turn']} | {order} | {t['damage']} |")
            rows.extend(
                [
                    "",
                    f"合计 {b['total']}。按出牌窗口归集，"
                    + "、".join(
                        f"{label(k)} {x}"
                        for k, x in Counter(b["credited_hits"]).most_common()
                    )
                    + "。",
                    "",
                ]
            )
        rows.extend(
            [
                "### 原开局换随机流",
                "",
                "每组重新开始。原来通过的那次不计入。这个开局因已知通关而入选，只能用于判断该局是否容易复现。",
                "",
                "| 配置 | 尝试 | 过一幕 | 过二幕 | 通关 | 爽胜 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for z in repeat["reruns"]:
            if z["opening"] == win["opening"] and z["hero"] == win["hero"]:
                r = z["results"]
                rows.append(
                    f"| {z['key']} | {r['n']} | {r['act1']} | {r['act2']} | {r['won']} | {r['joy_win']} |"
                )
        rows.append("")
    return "\n".join(rows).rstrip() + "\n"


def markdown():
    from pathlib import Path

    def load(p):
        return json.loads(Path(p).read_text())

    return render(
        load("results/graph116.json"),
        load("results/graph116-wins.json"),
        load("knowledge/graph.json")["nodes"],
    )


if __name__ == "__main__":
    from pathlib import Path

    Path("GRAPH116_WINS.md").write_text(markdown())
