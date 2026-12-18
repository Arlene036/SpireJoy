# JoyRM 1 · 独立终局评分器

这是模型二。它能单独回答两件事。终局牌组有哪些可配合的组件，最后两场首领战里有哪些可追溯的联动打出了有效伤害。模型一负责玩游戏。模型二没有可训练权重，发布物包含规则、版本化的效果表、事件解析器、命令行和示例。它用人工设计的规则提供强化学习信号。没有用人类偏好对拟合神经网络。

## 独立使用

解压 `JoyRM-1.zip` 后进入解压目录。Python 3.11+ 即可，不需要主策略、游戏、PyTorch 或网络。项目内可在 `spirejoy` 目录使用同一接口。

```sh
uv run --no-project python -m joyrm --version 1 --pretty example_deck.json
uv run --no-project python -m joyrm --version 1 --pretty example_run.json
echo '{"deck":["MASTER_PLANNER","PREPARED","SURVIVOR"]}' | uv run --no-project python -m joyrm --version 1 --pretty
```

`example_deck.json` 是两张牌的单元测试。`example_run.json` 来自纯胜负策略的一场模拟胜局，只有终局永久牌组、两战记录和胜负。两个 `*_score.json` 给出期望结果。每行一个 JSON 对象，可读标准输入、文件和 gzip。每张牌填 ID 或 `[ID, 是否已升级]`，重复牌逐张列出，未知 ID 报错。只有牌组时只给构筑分。局内记录沿用 SpireJoy v0.111.0 的事件格式，按序号保存回合、能量、格挡和事件载荷。`bosses` 是按战斗编号索引的对象，每战含 `boss` 和 `events`。缺失战斗记录的胜局拒绝结算。

```python
from joyrm import RewardModel

rm = RewardModel()
sheet = rm.build(["MASTER_PLANNER", "PREPARED", "SURVIVOR"])
print(sheet["profiles"]["skill_reuse"]["missing"])  # ['energy']
# rm.evaluate(game) gives the full receipt. rm(game) returns one scalar.
```

## 评分合同

```text
MODEL 1   Policy                                    MODEL 2   JoyRM
Build + combat → finish the run → final deck ──────→ role lookup → 11 profiles → B
                                → boss events ─────→ event graph → 2 fights ──→ C
                                → outcome W ───────────────────────────────────┐
                                                    J = (B + C) / 2           │
PPO + branch comparison ← one terminal scalar R ← W × (0.10 + 0.90 J) ←───────┘
```

**B 评构筑潜力。** 每个方向需要一个核心功能和若干配套功能。核心存在记为 1。同名核心的其他副本也不能给自己补配套。其他牌按实体计数，同一张可以提供多个功能。配套功能有 $n$ 张、半饱和数量为 $k$ 时，支撑度为 $s=1-2^{-n/k}$。方向得分为所有支撑度的几何平均和最低支撑度的乘积再开平方。缺任一必需功能即为 0。取最强方向作为 B，保留所有有核心的方向及其细目。没有核心则 B 为 0。

| 方向 | 核心功能 | 配套功能及半饱和张数 |
| --- | --- | --- |
| 弃牌获益 | 弃牌接收端 | 弃牌 2，补牌 2 |
| 技能再利用 | 技能再利用引擎 | 弃牌 3，补牌 3，技能 4，回费 1 |
| 补牌触发 | 补牌收益 | 补牌 3 |
| 费用周转 | 回费 | 补牌 3，费用出口 1 |
| 连续出牌 | 出牌收益 | 免费牌 2，补牌 2 |
| 消耗联动 | 消耗收益 | 主动消耗 2 |
| 力量多段 | 力量来源 | 多段攻击 2 |
| 攻击复制 | 攻击复制功能 | 快攻 2，补牌 2 |
| 衍生牌 | 衍生牌收益 | 衍生牌来源 2 |
| 命中触发 | 命中收益 | 快攻或衍生牌 2 |
| 格挡联动 | 格挡收益或保留 | 格挡 3 |

**C 评实际出牌。** 在最后两场首领战逐次追踪实体和能量流。允许额外抽取、生成、弃牌自动使用、先获得再支付的能量。只采纳同回合、敌人行动前、不同实体之间的连接。只计可归因的直接有效伤害，每次扣血至多记一次，溢出伤害不计。一次伤害有多条关联时，明细均摊给各对连接。以 $p$ 表示关联伤害占该战全部有效伤害的比例，$t$ 为打出关联伤害的回合数。

$$
C=\mathrm{mean}_{f=1,2}\left[\sqrt{p_f}\left(0.75+0.25\min(1,t_f/2)\right)\right]
$$

**R 只结算一次。** 胜局 $R=0.10+0.45B+0.45C$，败局 $R=0$。有战斗证据的败局也会显示可用分项，缺失实战证据时 C 和 J 留空。B、C、J 和 R 都在 0 到 1 之间。权重、阈值及 11 种功能组合都是待检验的设计选择。模型一看不到评分明细，训练只接收 R。对照策略使用 W，两个策略可用同一评分器复核。

## 来源和边界

- [阿叶的快乐日常，05:20–05:34](https://www.bilibili.com/video/BV1oHPbzvEAL/?t=320) 的猎人录像里，第四回合出现弃两张、手牌补充、杂技+ 和再次弃牌的连续画面。[06:53](https://www.bilibili.com/video/BV1oHPbzvEAL/?t=413) 进入第六回合。[李日月轩，18:02–18:12](https://www.bilibili.com/video/BV1mS3d6iEet/?t=1082) 的战士录像里，重复牌面与敌方生命下降同时出现。这些是无声抽帧观察，只启发衡量维度。画面不能证明每点伤害来自哪张牌。真人决策、弹幕、评分、评论和社区抓取率均未用作训练样本。
- `model.json` 收录 595 个 ID，其中 408 个至少有一个功能标签。基于模拟器的同版本结构化特征，另在 256 局训练轨迹中识别已登记状态、弃牌和生成事件。新增标签需观察到至少两次且占该牌打出记录的 60% 以上。手工把部分状态和衍生物映射为功能，功能覆盖有偏差。没有因某张牌被拿到而直接奖励。`draw` 取自宽口径静态特征，可能包含生成补手。重复配套仍能提高分数，可能间接偏爱厚牌组。
- B 和 C 分别核算。最强构筑可能没有贡献实际伤害。C 会漏掉上状态后跨回合获益、纯防御和不在事件链内的贡献。没有独立验证遗物、附魔、每种卡的完整效果或完整牌局体验。没有以玩家剩余血量、卡组大小、跳过率或卡名为奖励。分数不代表真人满意概率。

## 查错模式

```sh
uv run --no-project python -m joyrm --version 1 --audit --pretty example_run.json
```

`audit.profiles` 记录核心牌在几场首领战打出，以及有几场同时打出了各类配套的至少一张。这里按牌名统计，不能证明同一实体或因果。`warnings` 标出没有完整配套、缺少首领记录、核心未打出、配套未同战出现、构筑高而实战低等情况。`without_one` 逐种去掉一张牌，重算构筑分和最强方向。没有虚构删牌后的战斗或胜率。这些检查在独立评分完成后进行，对本次训练分数没有影响。
