"""Render a local-only, localized win sheet from a verified simulator replay."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from effect_rules import load_vocab
from g53_screen import execute
from g61_eval import file
from g61_play import settings
from g61_policy import BASE, TEST
from v8_collect import digest
from v9_data import decode

LANG = Path("../sts2-rs/crates/sts2-workbench/data/game/localization_zhs")


def labels(filename):
    return {
        k[:-6].removesuffix("_CARD"): v
        for k, v in json.loads((LANG / filename).read_text()).items()
        if k.endswith(".title")
    }


def render(row):
    key = row["actor"]
    h = row["hero"]
    opening = TEST[row["index"]]
    cmd, env = settings(key, h, opening, False)
    g = json.loads(execute(cmd, env).stdout)
    with TemporaryDirectory() as folder:
        f = Path(folder) / "events"
        if cmd[5] != "eval":
            raise ValueError("needs greedy replay")
        cmd[5:7] = ["moves", f]
        moves = json.loads(execute(cmd, env).stdout)
        if not g["won"] or any(
            moves[k] != g[k] for k in ("won", "floor", "bosses", "picks", "deck")
        ):
            raise ValueError("different trace")
        state = list(decode(f))[-1]
    cards = labels("cards.json")
    relics = labels("relics.json")
    vocab = load_vocab()

    def card(k):
        return cards.get(k.removesuffix("_CARD"), k)

    def reward(t, c):
        return card(vocab[c][1]) if t == 17 else "跳过" if t == 18 else str(t)

    items = [vocab[i][1] for i in state["cat"][state["sec"] == 8, 17]]
    copies = Counter(card(k) + ("+" if up else "") for k, up in g["deck"])
    lines = [
        f"# 猎人 A10 · 开局 {opening}",
        "",
        f"模型 `{key}`，终局 {len(g['deck'])} 张。局末 J 为 {row['proxy']['joy']:.3f}。独立验收 Pulse 为 {row['pulse']:.3f}，门槛 {row['threshold']:.3f}。以下记录来自模拟器。",
        "",
        "## 终局永久牌组",
        "",
        "、".join(k + (f" ×{n}" if n > 1 else "") for k, n in copies.items()),
        "",
        f"## 决策 {state['index']} 的 {len(items)} 件遗物",
        "",
        "、".join(relics.get(k, k) for k in items),
        "",
        "## 两场最终 Boss",
        "",
        "括号内的自动打出来自事件标志。力量增加只计记录中的自身正增量。相邻事件无法单独证明因果。",
    ]
    final = sorted(
        (int(i), b)
        for i, b in g["bosses"].items()
        if b["room"] == "boss" and b["act"] == 3
    )
    for (_, b), ref in zip(final, row["final"], strict=True):
        if b["boss"] != ref["boss"]:
            raise ValueError("wrong boss order")
        lines += [
            "",
            f"### {b['boss']} · 力量峰值 {ref['strength_peak']}",
            "",
            "| 回合 | 顺序 | 小刀 | 力量增加 |",
            "|---|---|---|---|",
        ]
        events = [v for _, v in b["events"]]
        for t in sorted({v[0] for v in events if v[3][0] == "play"}):
            seq = [e for a, _, _, e in events if a == t]
            pos = sum(
                e[2]
                for e in seq
                if e[0] == "power" and e[1] == "Strength" and e[3] and e[2] > 0
            )
            plays = [e for e in seq if e[0] == "play"]
            names = " → ".join(card(e[2]) + ("（自动）" if e[3] else "") for e in plays)
            lines.append(
                f"| {t} | {names} | {sum(e[2] == 'SHIV' for e in plays)} | {pos} |"
            )
    lines += [
        "",
        "## 奖励选牌",
        "",
        "张数取每次选择前的永久牌组。候选按界面顺序列出。",
        "",
        "| 幕 | 层 | 张数 | 选择 | 候选 |",
        "|---|---|---|---|---|",
    ]
    for (a, f, opts, i, j), state in zip(g["picks"], g["kg"], strict=True):
        if state[0] != j:
            raise ValueError("mismatched offer")
        options = [reward(*o) for o in opts]
        lines.append(
            f"| {a} | {f} | {len(state[1])} | {options[i]} | {' / '.join(options)} |"
        )
    dest = BASE / f"{key}-{h}-{opening}.md"
    dest.write_text("\n".join(lines) + "\n")
    print(dest)


if __name__ == "__main__":
    report = json.loads(Path("results/graph61-wins.json").read_text())
    for win in report["wins"]:
        if win["actor"] == "topFlat" and win["hero"] == "Silent":
            if digest(file(win["actor"])) != report["files"][win["actor"]]:
                raise ValueError("replay set changed")
            render(win)
