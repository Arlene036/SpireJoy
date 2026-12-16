# SpireJoy

[V3 英文架构图、训练目标与三策略同种子对照](spirejoy/ARCHITECTURE_V3.md)

**Learning Human-Interpretable and Enjoyable Deck-Building Strategies through Multi-Objective Reinforcement Learning**

Can we get more spectacular wins without giving up the strengths of an existing Slay the Spire 2 agent?

**[V3 实验结果与局限](spirejoy/V3_RESULTS.md) · [汇总数据](spirejoy/results/) · [模拟入口](spirejoy/v3_play.py)**

V3 combines learned build and combat decisions. An ablation checks how much of the effect depends on retrieving targeted branches. Human enjoyment remains unmeasured on the new panel.

## Original pilot

SpireJoy combines a frozen Instinct policy with a small, inspectable card-reward model. Instinct ranks legal choices. SpireJoy can promote its runner-up using deck concepts learned from simulated wins and Boss highlights. All combat decisions stay with Instinct.

**[Run the original pilot](spirejoy/README.md)**

## 研究问题

- **主线**　原版先给出两个候选。加入爽感模型以后，战士和猎人能否在保持通关率的同时打出更多爽局？
- **RQ1**　完全移除原版的抓牌推荐，只用四个或八个套牌概念，加上幕、厚度和候选牌信息，能保留多少胜率？
- **RQ2**　提高爽感模型在联合决策中的权重，会怎样影响胜率、爽胜占胜场的比例和每次开局获得爽胜的概率？

首轮在 A10 模拟器中完成。爽感用爆发、长连打、烧牌运转、速杀四类事件近似。人工概念只能解释抓牌模型的打分，未验证真人学习效果。这里只评估抓牌，路线、商店、删牌、升级和战斗都沿用原版。

## Provenance

Forked from [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. The original [project README](UPSTREAM.md), [MIT license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md) are preserved. The new code and pilot checkpoints live in [spirejoy/](spirejoy/). Independent research, unaffiliated with Mega Crit.
