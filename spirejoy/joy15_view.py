"""Build an offline, local-only inspection table from the paired development audit."""

import json
import re
from html import escape
from pathlib import Path
from statistics import mean

from joy15_probe import ROOT

LANG = Path("../sts2-rs/crates/sts2-workbench/data/game/localization_zhs")


def clean(x):
    return re.sub(r"_CARD$", "", x).replace("_", "").lower()


def names(entity):
    f = LANG / (entity + "s.json")
    if not f.exists():
        return {}
    return {
        clean(k[:-6]): escape(v)
        for k, v in json.loads(f.read_text()).items()
        if k.endswith(".title")
    }


STYLE = """
:root{color-scheme:dark;--fg:#f7f1dd;--g:#79e7be;--sub:#a7bbb7;--line:#304846;--amber:#fdd589}
*{box-sizing:border-box}body{background:#0d191c;color:var(--fg);font:16px/1.65 system-ui;margin:auto;padding:32px 5%;max-width:1250px}
small,p{color:var(--sub)}h1{font-size:clamp(26px,4vw,42px);line-height:1.25;margin:.35em 0}
h2{margin:1.6rem 0 .75rem;font-size:21px}p{margin:.45em 0 1em}b,em{color:var(--amber);font-style:normal}
a{color:var(--g);text-decoration:none}a:hover{text-decoration:underline}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:6px;margin-top:22px}nav a{background:#182d31;padding:.5rem .85rem;border-radius:6px}
section,header{border:1px solid var(--line);padding:clamp(14px,3vw,28px);border-radius:16px;margin:1rem 0;background:#132326}
section:target{border-color:var(--amber)}section>a{float:right}section h2{margin-top:.5rem}
.wrap{overflow-x:auto}table{border-collapse:collapse;min-width:695px;width:100%;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:.58rem;border-bottom:1px solid var(--line);white-space:nowrap}td:first-child,th:first-child{text-align:left}th{font-size:.88rem;color:var(--sub);font-weight:500}
.plus{color:var(--g)}.minus{color:#ffab92}.zero{color:#a4b5b4}
summary{cursor:pointer;color:var(--g);padding:.7rem 0}summary:hover{color:var(--amber)}
details+details{border-top:1px solid var(--line)}
"""
INTRO = (
    """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>SpireJoy · 组件重放对照</title>
<style>"""
    + STYLE
    + """</style><body><header id="top">
<b>SPIREJOY　/　A10　·　JOYRM 15 离线验证</b>
<h1>关掉一张牌，这套牌还转得动吗？</h1>
<p>同一场 Boss，保留卡牌、费用与初始牌序。模拟器逐个关闭出牌主体或开局遗物，再让冻结的 JoyRM 14 训练策略重新出牌。每场只筛两张实际使用的原牌和一件可验证的开局遗物。每场独立重放，结果不接入训练。</p>
<b>单项贡献</b>　完整输出 − 关闭一项后的输出。正数表示完整组打得更多。<br>
<b>组合交互</b>　完整 − 只关甲 − 只关乙 + 两者都关。正数还可能来自击杀线、白花费或换了出牌路线。<br>
<small>前 3、6 回合统计敌人实际失血。转化回合要求资源传递后有伤害或实耗格挡。同局比较 1 组原决策和 5 组随机决策。避开失效牌时，屏蔽可替代的手动出牌选项。正负号变化说明结论对操作方式敏感。</small>
"""
)


def number(x):
    cls = "plus" if x > 0 else "minus" if x < 0 else "zero"
    return f'<td class="{cls}">{x:+.1f}</td>' if x else '<td class="zero">0</td>'


def table(head, rows):
    return (
        '<div class="wrap"><table><thead><tr>'
        + "".join(f"<th>{x}</th>" for x in head)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def section(game, heading, anchor, cards, relics):
    def label(r):
        masks = [k for k in (1, 2, 4) if k & (r["i"] | r["j"])]
        return " × ".join(
            (relics if bit == 4 else cards).get(clean(k), escape(k))
            for k, bit in zip(r["labels"], masks, strict=True)
        )

    main = []
    sub = []
    for r in game["stats"]:
        lhs, rhs = r["d"]
        row = (
            [mean(x[i] for x in lhs) for i in (1, 2)]
            + [mean(x[2] for x in rhs)]
            + [mean(x[i] for x in lhs) for i in (3, 4)]
        )
        n = sum(x[0] for x in lhs)
        cross = f"{r['cross6']} / {r['n']}" if r["j"] else "—"
        main.append(
            f"<tr><td>{label(r)}</td>"
            + "".join(map(number, row))
            + f"<td>{n:+d} / {r['n']}</td><td>{r['exposure6']} / {r['n']}</td><td>{cross}</td></tr>"
        )
        for method, ds in zip(("原策略", "避开"), r["d"], strict=True):
            sub.append(
                "<tr><td>"
                + label(r)
                + " · "
                + method
                + "</td>"
                + "".join(number(x[2]) for x in ds)
                + "</tr>"
            )
    stat = game["stats"]
    text = f'<section id="{anchor}"><a href="#top">目录 ↑</a><small>{heading}　/　候选原牌副本 {game["targets"][0]}、{game["targets"][1]}　·　遗物槽 {game["slot"]}</small>'
    text += "<h2>" + "　·　".join(label(r) for r in stat if r["j"] == 0) + "</h2>"
    path = any(r["paid"] for r in stat)
    text += (
        "<p>"
        + (
            "原局前六回合有经过两张受测牌、最终产生战果的同回合传递路径。"
            if path
            else "前六回合未确认两张受测牌在同一回合连到同一个战果。跨回合启动仍可能有效。"
        )
        + "遗物只核对开局变化，无法还原完整资源来源。</p>"
    )
    text += table(
        [
            "组件 / 组合",
            "前 3 回合",
            "前 6 回合",
            "避开 · 前 6",
            "全战",
            "转化回合 ≤6",
            "胜场差",
            "触发覆盖",
            "单关后覆盖",
        ],
        main,
    )
    text += "<small>除「避开」列外均按原策略。显示 6 组均值，胜场差是 6 组合计，组合行按交互公式。触发覆盖看前 6 回合完整组是否打出受测牌。单关后覆盖要求关掉任一项后，另一张受测牌仍能打出。遗物按开局效果筛选。0/6 时交互可能来自另一项完全失去了发挥机会。</small>"
    text += (
        "<details><summary>展开每组前六回合的差值</summary>"
        + table(["条件", "原局", "随机 1", "随机 2", "复测 1", "复测 2", "复测 3"], sub)
        + "</details></section>"
    )
    return text


def render(games):
    if len(games) != 16 or any(r["n"] != 6 for g in games for r in g["stats"]):
        raise ValueError("incomplete audit")
    cards, relics = names("card"), names("relic")
    nav, body = [], []
    for n, g in enumerate(games):
        char = "战士" if g["role"] == "Ironclad" else "猎人"
        heading = f"{char} {n // 2 % 4 + 1}　·　第 {n % 2 + 1} 战"
        nav.append(f'<a href="#f{n}">{heading}</a>')
        body.append(section(g, heading, f"f{n}", cards, relics))
    return (
        INTRO
        + "<nav>"
        + "".join(nav)
        + "</nav></header>"
        + "".join(body)
        + "</body></html>"
    )


if __name__ == "__main__":
    records = json.loads((ROOT / "local-effects.json").read_text())
    (ROOT / "effects.html").write_text(render(records))
