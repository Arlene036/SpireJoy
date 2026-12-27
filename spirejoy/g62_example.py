"""Render a local-only, localized win sheet from a verified simulator replay."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from effect_rules import load_vocab
from g26_eval import encode, identity
from g53_screen import execute
from g61_example import labels
from g62_expand import setup
from g62_policy import BASE
from g62_schedule import get, schedule, tasks
from joyrm.settled30 import evaluate
from pulse_reward import Pulse
from v8_collect import digest
from v9_data import decode


def render():
    ref = Path("results/graph62-first.json")
    row = json.loads(ref.read_text())
    _, h, opening, stream, cut, _, _ = tasks(
        "open", BASE / "first", schedule(get()), row["batch"] - 1
    )[row["task"]]
    if cut or row["hero"] != h or identity(BASE / "first") != row["model"]:
        raise ValueError("invalid saved training example")
    cmd, env = setup(BASE / "first", h, opening, stream, "unit", cut)
    g = json.loads(execute(cmd, env).stdout)
    with TemporaryDirectory() as folder:
        f = Path(folder) / "events"
        cmd[5:7] = ["trace-cal", f]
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
        f"# 猎人 A10 · 训练复盘 · 开局 {opening}",
        "",
        f"从第一层训练的对照组，第 {row['batch']} 批。此开局经过筛选，不计入独立评测。终局 {len(g['deck'])} 张。局末 J 为 {row['J']:.3f}。独立验收 Pulse 为 {row['pulse']:.3f}，门槛 {row['cut']:.3f}。以下记录来自模拟器。",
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
    if (
        len(final) != 2
        or abs(Pulse(h).target({"won": True, "bosses": dict(final)}) - row["pulse"])
        > 1e-9
        or abs(evaluate(g, full=True)["joy"] - row["J"]) > 1.0e-9
    ):
        raise ValueError("score drift")
    out = {"source": digest(Path(__file__)), "reference": digest(ref), "stats": []}
    for _, b in final:
        plays = [a for _, (_, _, _, a) in b["events"] if a[0] == "play"]
        n = Counter(a[1] for a in plays)
        counts = Counter(a[0] for _, (_, _, _, a) in b["events"])
        stats = {
            "boss": b["boss"],
            "turns": b["turns"],
            "draw": counts["draw"],
            "discard": counts["discard"],
            "plays": len(plays),
            "reused_instances": sum(int(x > 1) for x in n.values()),
            "repeat_plays": sum(x - 1 for x in n.values()),
            "strength_peak": max(b["strength"], default=0),
        }
        out["stats"].append(stats)
        lines += [
            "",
            f"### {b['boss']} · 力量峰值 {stats['strength_peak']}",
            "",
            f"共 {len(plays)} 次出牌、{counts['draw']} 次抽牌事件、{counts['discard']} 次弃牌事件。{stats['reused_instances']} 个牌实例打出了多次。重复出牌可能包含自动打出。",
            "",
            "| 回合 | 顺序 | 抽牌 | 弃牌 | 小刀 | 力量增加 |",
            "|---|---|---|---|---|---|",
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
                f"| {t} | {names} | {sum(e[0] == 'draw' for e in seq)} | {sum(e[0] == 'discard' for e in seq)} | {sum(e[2] == 'SHIV' for e in plays)} | {pos} |"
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
    dest = BASE / "first-silent.md"
    dest.write_text("\n".join(lines) + "\n")
    Path("results/graph62-example.json").write_text(encode(out) + "\n")
    print(dest, out["stats"])


if __name__ == "__main__":
    render()
