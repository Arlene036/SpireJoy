"""Create comparable public tables after a scheduled diagnostic endpoint."""

import csv
import json
import shutil
from pathlib import Path

from v5_report import CARDS
from v9_collect import PANEL, ROLES, ROOT
from v9_eval import report

NAMES = {
    "JUGGLING": "杂耍",
    "THRASH": "痛殴",
    "STOKE": "添柴",
    "BLOODLETTING": "放血",
    "MASTER_PLANNER": "谋划专家",
    "CORROSIVE_WAVE": "腐蚀波",
    "GRAND_FINALE": "华丽收场",
    "ADRENALINE": "肾上腺素",
    "ACROBATICS": "杂技",
    "PREPARED": "早有准备",
    "ENVENOM": "涂毒",
}


def counts(row, k):
    a, b = row[k + "_taken"], row[k + "_offered"]
    if not b or int(b) == 0:
        return "—"
    return f"{a}/{b} ({int(a) / int(b):.1%})"


def endpoint(updates):
    dest = Path("results")
    locations = {
        "V8-B": ROOT / "pilot" / "V8-B",
        **{f"V9-{u}": ROOT / f"quick-{u}" / "V9" for u in updates},
    }
    tasks = {
        k: [(r, s, p / f"{r}-{s}.gz") for s in PANEL for r in ROLES]
        for k, p in locations.items()
    }
    stem = dest / "v9-paired"
    stats = report(tasks, stem)
    rows = {
        (r["role"], r["card"]): r
        for r in csv.DictReader(stem.with_suffix(".csv").open())
    }
    same = {}
    log = []
    for i in range(1, max(updates) + 1):
        where = ROOT / "r0" / f"{i - 1:02d}"
        for key in ["V9", "W", "P", "F"] if i == 1 else ["V9"]:
            info = json.loads((where / key / "summary.json").read_text())
            log.append({"update": i, **info})
    (dest / "v9-training.json").write_text(json.dumps(log, indent=2))
    for u in updates:
        for f in ["menus", "audit"]:
            shutil.copyfile(
                ROOT / f"quick-{u}" / f"{f}.json", dest / f"v9-{u}-{f}.json"
            )
        same[f"V9-{u}"] = json.loads((dest / f"v9-{u}-menus.json").read_text())
    text = [
        "## 快速验证",
        "",
        "V9-1 和 V9-4 分别表示主组完成 1 次、4 次更新。只列已完成的评测。战士和猎人各用相同的 48 个独立起点执行贪心策略。社区差距只对同角色所有已列模型都见过至少 10 次、社区见过至少 100 次的牌计算。按提供次数加权。每多一个模型就重算共同覆盖集。",
        "",
        "[逐卡结果](results/v9-paired.csv) · [配对区间](results/v9-paired.json) · [梯度和训练量](results/v9-training.json)",
        "",
        "|角色|策略|社区差距 pp|覆盖率|同菜单改变 / 总数|平均 TV|通关|胜局牌数|跳过率|胜局 S|全部开局 J|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, name in zip(ROLES, ["战士", "猎人"], strict=True):
        st = stats[r]
        for k, v in st["policies"].items():
            g = st["community_gap"]
            skip, n = v["skips"]
            m = same[k][r]["policies"]["V9"] if k in same else None
            change = f"{m['changed']}/{m['menus']}" if m else "—"
            tv = f"{m['tv']:.3%}" if m else "—"
            text.append(
                f"|{name}|{k}|{g[k]['weighted_pp']:.2f}|{g['coverage']:.1%}|{change}|{tv}|{v['wins']}/{v['runs']} ({v['W']:.1%})|{v['size_win']:.2f}|{skip / n:.1%}|{v['S_win']:.3f}|{v['J']:.3f}|"
            )
    text += [
        "",
        "TV 为同一公开菜单上两个动作概率分布的总变差距离。菜单来自冻结的历史策略，和独立开局分开。抓取数按每个奖励菜单中出现过该牌的次数计算，同一菜单重复出现只计一次。",
        "",
        "|卡牌|社区|" + "|".join(locations) + "|",
        "|---|" + "---:|" * (len(locations) + 1),
    ]
    for r in ROLES:
        for c in CARDS[r]:
            text.append(
                "|"
                + NAMES[c]
                + "|"
                + "|".join(counts(rows[r, c], k) for k in ["community", *locations])
                + "|"
            )
    text += [
        "",
        "### 胜局两场 Boss 各自计数后取平均",
        "",
        "|角色|策略|有效入手|连续运转|联动边|每回合有效额外抽牌|12 回合 S|与 V8-B 共同通关数|同胜局 ΔS|同胜局 Δ牌数|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, name in zip(ROLES, ["战士", "猎人"], strict=True):
        for k, v in stats[r]["policies"].items():
            d = v["win_boss_means"]
            text.append(
                f"|{name}|{k}|{d['access']:.2f}|{d['sustain']:.2f}|{d['link']:.2f}|{d['effective_extra_per_turn']:.3f}|{v['S12_win']:.3f}|{v['common_wins']}|{v['common_delta_S']:+.3f}|{v['common_delta_size']:+.2f}|"
            )
    text += [
        "",
        "前三列是原始量。额外抽牌只看前八回合内能追到实际收益的不同实例，按观察回合加权。12 回合 S 按胜局汇总。每个角色 48 局的胜率，一局就能改变 2.08 个百分点。只对独立起点做 2,000 次成对重抽样，区间未包含跨训练种子变异。",
        "",
        "### 训练信号",
        "",
        "|更新|组别|自主动作总数|菜单|全部选项|续局|可排序菜单|排序对|四次均同胜的对|实际排序系数|梯度余弦|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in log:
        t = record["training"]
        rank = record["ranking"]
        grad = record["gradient"]
        cosine = grad["cosine"]
        cos = f"{cosine:.3f}" if cosine is not None else "—"
        text.append(
            f"|{record['update']}|{record['arm']}|{t['available']}|{t['menus']}|{t['options']}|{t['suffixes']}|{rank.get('ranked', 0)}|{rank.get('pairs', 0)}|{rank.get('double_win_4x', 0)}|{grad['coef']:.4f}|{cos}|"
        )
    for u in updates:
        text += [
            "",
            f"第 {u} 次更新的[同菜单分层](results/v9-{u}-menus.json)和[分叉审计](results/v9-{u}-audit.json)。",
        ]
    page = Path("V9_RESULTS.md")
    page.write_text(
        page.read_text().split("## 快速验证")[0].rstrip()
        + "\n\n"
        + "\n".join(text)
        + "\n"
    )


if __name__ == "__main__":
    endpoint([i for i in [1, 4] if (ROOT / f"quick-{i}" / "complete").exists()])
