"""Read-only summaries for monitoring the local fixed-budget study."""

import json
from pathlib import Path
from statistics import median

from v9_collect import ROLES, ROOT


def publish():
    rows = sorted(
        ROOT.glob("r[012]/[0-9][0-9]/*/summary.json"), key=lambda p: p.stat().st_mtime
    )
    log = ROOT / "times.jsonl"
    times = (
        [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    )
    times = [x["seconds"] for x in times if x["update"] > 1]
    status = ROOT / "status.json"
    info = (
        json.loads(status.read_text())
        if status.exists()
        else {"phase": "initial collection"}
    )
    report = [
        "# SpireJoy V9-3 · 本地训练监控",
        "",
        f"主组第一个训练种子已完成 {sum(p.parent.name == 'V9' and p.parts[-4] == 'r0' for p in rows)} 次更新。当前快速验证目标为 4 次。共保存 {len(rows)} 份检查点。最近一次写入的阶段为 `{info['phase']}`。这份记录按阶段刷新，进程退出后可能保留旧状态。",
        "",
    ]
    if "error" in info:
        report += ["```text", info["error"], "```", ""]
    if times:
        report += [
            f"最近 12 次独立更新耗时中位数为 {median(times[-12:]) / 60:.1f} 分钟。",
            "",
        ]
    report += [
        "## 1. 结构与目标",
        "",
        "[结构图](../../../README.md#network) · [实验口径](../../V9_RESULTS.md)",
        "",
        "共享三层，构筑与战斗各有第四层、策略头和两条价值头。主组按 0.2 W + 0.8 WS 训练两塔并排序。W 只看胜负，P 只改 PPO 和价值，F 只改排序。",
        "",
        "## 2. 评测",
        "",
        "真人爽胜率和学习迁移均未测。下表只取独立评测文件，训练母线与强制试选分支不计入胜率。",
        "",
    ]
    for phase in ["quick-1", "quick-4"]:
        p = ROOT / phase / "results.json"
        if not p.exists():
            report += [f"{phase} 尚未完成。", ""]
            continue
        results = json.loads(p.read_text())
        report += [
            f"[逐卡抓取表](./{phase}/results.csv) · [同菜单对照](./{phase}/menus.json)",
            "",
            "|角色|模型|社区差距 pp|通关|胜局 S|全局 J|胜局牌数|",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for role in ROLES:
            data = results[role]
            for label, s in data["policies"].items():

                def fmt(v):
                    return "—" if v is None else f"{v:.3f}"

                gap = data["community_gap"][label]["weighted_pp"]
                report.append(
                    f"|{role}|{label}|{fmt(gap)}|{s['wins']}/{s['runs']}|{fmt(s['S_win'])}|{fmt(s['J'])}|{fmt(s['size_win'])}|"
                )
        report.append("")
    report += [
        "## 3. 构筑信号",
        "",
        "同胜对要求两个选项各四次全部通关。首选改变数只看训练菜单，独立菜单另报。",
        "",
        "|检查点|可用动作|排序菜单|同胜对 / 全部排序对|排序权重|梯度余弦|训练菜单首选改变数|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for path in reversed(rows):
        r = json.loads(path.read_text())
        rank, grad = r["ranking"], r["gradient"]
        label = str(path.parent.relative_to(ROOT))
        cosine = grad["cosine"]
        value = "—" if cosine is None else f"{cosine:.3f}"
        report.append(
            f"|[{label}]({label}/summary.json)|{r['training']['available']}|{rank.get('ranked', 0)}/{rank['menus']}|{rank.get('double_win_4x', 0)}/{rank.get('pairs', 0)}|{grad['coef']:.4f}|{value}|{r['menu_after']['changed']}|"
        )
    report += [
        "",
        "## 4. 诊断与边界",
        "",
        "设置了完整网格、事件闭合、策略和状态重放检查。单局路线排名不能证明某张卡的独立贡献。成长、持续组件启动及未追溯的回手和遗物贡献仍然缺失。",
    ]
    tmp = Path(ROOT / "progress.tmp")
    tmp.write_text("\n".join(report) + "\n")
    tmp.replace(ROOT / "progress.md")


if __name__ == "__main__":
    publish()
