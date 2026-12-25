# Graph 24 · 拿到一张牌，接下来在哪里试配套

## 模型如何使用图谱

战士和猎人共用权重。下面每对方括号是一枚 token，重复牌可按升级状态和数量合并。输入保留血量、金币等可见信息。注意力的 Q、K、V 均来自该层的 token，没有人工指定的核心牌查询。构筑侧接收按持有顺序查询的有向关联。战斗侧看到实际手牌、费用、敌人状态等，通过同一批战局的战果学习，战斗时不查询构筑图谱。

```text
BUILD INPUT • visible tokens at the reward menu
[run / hero, act, floor, A10, HP, gold] [boss] [map] [relic A] [potion B]
[deck A × 2] [deck B+] [deck C] ... [offer A] [offer B+] [offer C] [skip]

COMBAT INPUT • visible tokens at a play decision
[run] [player] [enemy A] [power] [hand A] [hand B+] [pile C] ...
[play A → enemy A] [play B] [end turn]

  IDs + section + category embeddings + MLP(numerical fields, static features)
                    [x₀] [x₁] ... [xₙ]   width 256
                                    │
           ┌── Frozen shared Transformer blocks 1 and 2 ───┐
           │ U = RMSNorm(X)                                │
           │ Q = U Wq    K = U Wk    V = U Wv              │
           │ Y = X + SelfAttention(Q,K,V)    4 heads × 64  │
           │ X′ = Y + SwiGLU(RMSNorm(Y))    256 → 704 → 256│
           └─────────────┬────────────────────────────┬────┘
                         │                            │
    DRAFT ONLY           │                            │
    [held B+] → [offer A]│   forward mean             │
    [offer A] → [held C] │   reverse mean             │
    separate weights   → +  gain × messages           │
            [A′] [B′] [C′] [skip]                     │
                         │                            │
             Frozen block 3 • same weights on both paths
                         │                            │
              BUILD TOWER                       COMBAT TOWER
    [gap] [supply] [order] ...                        │
      10 fields per offer                             │
    linear + learned gate → +                         │
            [A″] [B″] [C″] [skip]                     │
                         │                            │
               Block 4B + RMSNorm           Block 4C + RMSNorm
               Q ← state, options           Q ← state, actions
               K,V ← visible tokens         K,V ← visible tokens
               SiLU(option + kind + state) on each tower
                 ┌───────┴────────┐                   │
             Draft 256→1    Other build 256→1   Combat 256→1
                 │
    [routed score]  [same tower with both graph inputs off]
          └─────┬─────────────┘
     [10 graph fields] [10 centered fields] [deficit] [graph shift]
                │     22 → 2 shared linear weights + tanh
                ├── adjust the graph shift
                └── adjust a fraction of the deficit
                             │
    [unmet need] [order] [supply] [coverage] → support per card
  [raw A] [raw B] [raw C] [raw skip]  ← base tower
       │       │       │       │
  [ + ΔA ] [ + ΔB ] [ + ΔC ]   │      ← λ × support + bounded learned shift
       └───────┬───────┘       │
   keep mapped card mass       │      ← fixed sum in training
   keep mapped card max        │      ← fixed max in greedy play
       │       │       │       │
      [A]     [B]     [C]    [skip]   → pick one legal action

  INITIALIZATION  • identical frozen snapshot with draft head scaled by 0.30
  FIXED           • graph messages, gate, projection, mixer and prior
  TRAINABLE       • Block 4B, Block 4C and their policy heads

  Frozen JoyRM 17 • last two boss logs + outcome → J
  Training arms   • win W  |  guide and random W(.02+.98F⁴)
  Joint update    • clipped PPO + KL + two-stage ranking
  After Adam      • project draft score scale → check KL → accept or backtrack
```

### 图谱在何处起作用

1. **构筑输入**。按已有牌及持有次序查询供需关系。第 2 层后向候选传入两种方向的消息，按方向分别求均值，增益为 128。第 3 层后再注入 10 个描述当前供需和顺序的数值。遗物和药水以原策略实体进入模型，牌图中没有遗物节点。图谱版本 v0.115.0 的 183 个节点中，v0.111.0 单人模拟器可以映射 165 个来源和 161 个候选。同名不保证跨版本行为相同。
2. **候选排序**。每个有图谱证据的候选加上 $3.5g_i + 1.5\tanh((v_i-z_i)/1.5)$。$g_i$ 描述已有牌和候选相互需要的程度，$z_i$ 是关图原始分，$v_i$ 是学习图谱信息后经共享合并层调整的分数。映射牌在训练时保持总概率，在贪心推理时保持最大分数。图谱开关不会单独改变同一手的拿牌或跳过边界。原策略仍可学跳过。这也限制了图谱对已经成型的牌组直接提出停抓建议的能力。[具体实现](g15_model.py)


### 独立终局奖励

[JoyRM 17](joyrm/joy17.py) 是独立可执行的规则模型，整局结束才给一次回报。输入去掉图谱、策略分数和分叉标记。通关记为 $W=1$，失败为零。

$$
\begin{aligned}
P&=.30\,Output+.25\,Engine+.25\,Synergy+.20\,Realization\\
J&=\min(1,.50P+.25C+.25E+.15\max S)\\
R&=W(.10+.90J^2).
\end{aligned}
$$

$C$ 为资源转化，$E$ 为核心复用。力量、爆发、消耗循环、弃牌奇巧、毒、刀六种战斗表现只取最高值。纯胜负组只用 $R=W$。没有按卡名、跳过、小牌组、剩余血量或服从图谱给奖励。没有用真人决策、个人标注、视频观看量或弹幕训练。

[CS青木的真人实况，33 分 31 秒附近](https://www.bilibili.com/video/BV1DgDpBrE67/?t=2011)中，先看到牌生成到手里，再看到出牌和敌方生命变化。画面不能独立确认每点伤害的归属，也不能给出玩家的爽感分数。模拟器中用实例 ID、事件次序和有效伤害分开核对这些步骤。

在[基础终局规则](JOYRM16.md)之上，新增四类证据。生成物打出后产生实际效果、主动弃牌触发的牌接续到输出、已生效能力或遗物提供资源再转化、主动消耗原始牌后同回合重抽同一张原牌并再次有效命中。最后一项只证明确有重抽，不能证明消耗导致重抽。某次触发连续生成多个同类实例时逐个核对。来源可能是多份叠加能力时不判定具体牌的复用。

对一次 Boss 战，$m_k$ 是归入机制 $k$ 的伤害占全战有效伤害的比例。一次有效命中涉及多条路径时平分额度。$t_k$ 是有战果的回合数。令 $u$ 为至少有两个不同来源且跨回合生效的机制合计份额，$r$ 为同一来源在不同回合再次激活并产出战果的伤害份额。补充证据分别为

$$
Output'=\sqrt{\sum m_k^2},\quad Engine'=\sqrt{\sum m_k\min(t_k/2,1)},\quad Synergy'=\sqrt{u},\quad E'=\sqrt r .
$$

以上四项各取两场 Boss 的均值。另取 $Realization'=\sum_k\min(m_{k,1},m_{k,2})$。逐项取原分和补充证据的较大值，保留原有 $C$ 和风格加分。单次命中的伤害预算不会在机制间重复分配，但同一事件可改善多个维度。分数只能上调，存在偏爱某类机制的风险，须看重排比例与独立评测。这里的互补指标是事件证据，不能推出禁用组件后的因果收益。


## 抓牌之后再分一次叉

本轮比较图谱选位置和随机选位置。两组的起点、图谱参数、候选动作数、规则评分、优化器和评测方式一致。纯胜负组也开图，用图谱选出的同一批轨迹，只替换训练目标。另在新开局上复测封存的 Graph 23，观察整套改动的效果。图谱选位置同时改变了后续菜单的楼层、提供的卡牌和牌组状态。这个对照不能孤立估计连边的因果作用。

| 组别 | 训练中在哪里继续分叉 | 终局效用 | 排序损失中胜负和胜局质量的预算 |
| --- | --- | --- | --- |
| guide | 优先出现配套的菜单 | 分位加权 | 30% 和 70% |
| random | 随机菜单 | 分位加权 | 30% 和 70% |
| win | 与 guide 相同 | 胜负 | 100% 和 0% |

1. 复用每角色 64 个模拟开局，每局两个抓牌菜单。一个优先从起点策略低概率但有图谱支持的选择中抽，另一个随机。两个角色共 256 个菜单，第一幕 106 个、第二幕 82 个、第三幕 68 个。尝试全部 1,043 个合法选项，包括跳过。
2. 每个选项都交还起点模型，按首选继续打完。只考察后续最早的四个多选奖励菜单。若一个都没有，保留原续打，不补造第二条记录。随机组等概率选一个菜单。图谱组只在合法选项数与它相同的菜单里选，优先选与新牌有直接关系的不同候选最多的菜单，关系的任一方向均可。新牌必须仍在牌组。同分时选最大供需分较高的菜单，再同分优先保留随机位置。跳过或没有可查关系时仍可按供需分选择。找位置只看已模拟到的可见前缀，不查终局结果。部署时没有此过程。
3. 恢复两个位置的决策前状态，再次试遍全部合法动作。若位置相同，只模拟一次。之后构筑和战斗都取首选。重复原选择时，要求牌组、楼层、胜负、Boss 事件、抓牌记录、图谱状态和评分复现。两个层级的指定选择都只参与排序。训练不挑选事后最好的路线。

### 终局回报与排序


校准集来自不重叠的模拟训练开局，战士 463 场胜利，猎人 287 场胜利。参考胜局均为分叉续打，同开局可能贡献多个样本。这里没有玩家分数。

$$
F_h(r) = \frac{\#\{r_i<r\} + .5\#\{r_i=r\}}{N_h},
\qquad R_{rank}=W(.02+.98 F_h(R)^4).
$$

分位数为 50% 的胜局给 0.08125，90% 给 0.663，失败仍为零。这一变换会放大高分区间的差距，也会合并同一分位的胜局。它没有增加新的战斗信息。如果原分数无法稳定反映某个决策的影响，单靠变换可能只会放大噪声。评测用另一个固定规则 Pulse 标记高光，两套规则部分依赖同样的战斗事件，两者都欠缺真人效度验证。

在菜单上，动作 $i$ 的首选续打胜负记为 $b_i$，质量为 $q_i=R_{rank,i}$。根菜单有后续位置时，$w_i$ 取 $b_i$ 与该位置所有合法选项的平均胜率各一半。无后续位置时 $w_i=b_i$。第二层菜单直接使用各分支的 $w_i=b_i$。两个动作的质量只在各自的首选续打都通关时比较。对 $n$ 个选项构造

$$
d^W_{ij}=\frac{[w_i-w_j]_+}{n(n-1)},\qquad
d^Q_{ij}=\frac{b_i b_j [q_i-q_j]_+}{n(n-1)} .
$$

第二层的两种差额再除以第一层菜单的宽度。分别在各层、各角色内对两种差额各自归一，然后用表中比例混合成 $a_{ij}$。两层等权，两个角色等权。没有差额的动作对没有相应梯度。$m_i=z_i-z_i^{start}$ 是该动作相对起点的分数变化。在有图路径和关图路径分别最小化

$$
L_{rank}=\sum_{ij} a_{ij}\operatorname{softplus}(m_j-m_i).
$$

质量预算只指排序损失内部的系数。它不能保证质量贡献了 70% 的梯度，更不能保证 70% 的胜利有高光。根动作的质量仍取单条首选续打，后续分支的胜负会影响根排序，第二层质量的变化通过共享参数学习。这里依然可能低估必须连续调整多次策略才能兑现的投资。

### 两座塔如何更新

自然轨迹中的抓牌使用温度 1.5 和 16% 均匀探索，其他决策按策略分布采样。保留每局抓牌，最多另取 12 个其他构筑、24 个战斗决策。自然局优势为该局效用减同角色其他开局的均值。另复用每个根动作两次构筑取首选、战斗采样的续打。每条续打最多随机保留一个自主战斗动作，两条的优势分别为效用差和它的相反数。按角色与动作类型用均方根归一。构筑 PPO 只用自然轨迹。战斗 PPO 在自然轨迹与采样续打间各占一半。两座塔每步一起训练。

- 共 8 次 Adam 更新。抓牌、其他构筑、战斗学习率分别为 0.002、0.00008、0.000025。每步检查 KL，限制关图原始分差对起点分差的回归斜率不超过 1。记录熵，不单独发放熵奖励。

$$
\begin{aligned}
L_b &= \mathbb E_b[-\min(\rho A,\operatorname{clip}(\rho,.8,1.2)A)+\beta_b D_{KL}(\pi_{old}\Vert\pi)] \\
L &= .55 L_{draft}+.20 L_{build}+.25 L_{combat}+.20 L_{rank,on}+.20 L_{rank,off}.
\end{aligned}
$$


$\rho$ 是当前与旧策略对所选动作的概率比，三类 KL 系数依次为 0.025、0.10、0.20。信任区间检查覆盖 PPO 轨迹，抓牌分数斜率限制只检查自然菜单。训练第零步校验采样与重算的对数概率。第二层的首选续打另按贪心解码校验分数。两个误差上限均为 0.003。

## 验证范围

- 主评测为 114303000–114303499 和 114901000–114901499，战士猎人逐个开局配对。每组各 2,000 局。每段抽前 64 个开局，再跑关图和固定加分加倍的诊断。使用每段 5,000 次开局重抽，同种子的两角色保持绑定。区间覆盖开局抽样波动，没有覆盖重新训练的波动。未按测评分数选模型。
- 941 个固定抓牌菜单来自每角色 24 个开局。先固定起点开关图分歧的菜单和两个原选项，再比较不同模型的分数、排名和首选。没有正确选项标签。训练起点已用过图谱，测试关图不能代替从未使用图谱的训练。
- [后续菜单](g24_learning.py)在相同训练局面回放各检查点，再查询首选动作由起点策略继续打完的结果，用来判断是否拟合到了训练信号。两个位置相同时只算一次。这个测试和完整新开局的策略成绩分开报告。
- [配套机会](g24_routes.py)以每个开局等权，开局内两个根菜单等权，根动作与后续动作分别在各自菜单内等权。统计同一场 Boss 战中两张原牌都打出，以及事件记录中两张原牌之间的直接资源传递。该证据不能覆盖间接联动。另在[同菜单诊断](g24_links.py)中比较有边牌相对其他已映射牌和跳过的结果，在相同后续菜单出现时试算四条路线的交互。匹配条件是后续选牌序号、幕、楼层、动作种类与选项 ID 序列相同。生命、遗物、升级、经历和随机流可以不同。先拿牌会影响能否再遇到同一菜单，因此该诊断有筛选偏差。
- [合法出牌检查](g24_opportunities.py)限于通关且奖励选中过、终局仍有同名牌的局。只计最后两场 Boss 的原始牌实例，每次抽到后在同一回合内追踪至打出、弃掉、消耗或再次抽到。只要观察到一次合法机会就计一次。实际选择按动作类别计，相同实例被归为同类时另报。自动出牌和保留到下一回合的操作另有口径。逐局重放须与原日志一致。

[独立评测](g24_eval.py)按开局配对。Pulse 的三个维度分别侧重爆发、运转和连招，在角色内按固定参考分位进行分段线性归一。综合分取三者最大值的 70% 加三者总和的 10%。高光线采用旧参考胜局的第 75 百分位，战士约 0.7694，猎人约 0.7559。这个阈值只在旧参考样本上由分位数确定，新局的高光率可以变化。Pulse 与 JoyRM 都依赖战斗事件。新评测和旧规则都无法代替对构筑体验的独立真人评价。[参考文件](results/pulse-knots.json) · [评测规则](pulse_reward.py)

### 目标是否冲突

[梯度核对](g24_conflict.py)分别在起点和已训练检查点复算构筑梯度。比较第一层排序、后续排序和 PPO 含 KL 的加权损失梯度。抓牌头单列，构筑共享项只取排序有非零梯度的参数。第一次复算要求三项之和与实际保存梯度一致，两个时点的损失须与原训练日志一致。梯度余弦是局部量，无法代表 Adam、梯度方向变化与缩放共同作用后的结果。

最后一次更新只对抓牌头权重做了统一缩放。除以记录的缩放因子，在浮点误差内恢复缩放前的提案，检查斜率是否与当时相同。另对起点做同等幅度的放大，用来估计单纯拉大分差可能造成的改选。所有读出都在同一批训练菜单上测量，没有保存为独立策略。

[图谱分歧](g24_probe.py)只比较三张牌均已映射且关图首选拿牌的菜单。当原策略最高分的牌没有获得最高的直接图谱分时，记作一手分歧。对照关图原始分、仅叠加固定分和完整模型，观察网络图谱通路使多少次原本会发生的改选回到原选择，又额外促成多少次改选。此诊断检查的是分数和首选，不能检验玩家是否喜欢这些路线。

### 本地实验入口

以下命令使用研究工作区已有的模型权重、模拟器、父模型轨迹及环境。仓库只托管源代码、图谱及汇总。运行前须准备对应的私有产物。在 `spirejoy` 下执行。保留旧结果时，源文件、面板与产物摘要不一致会中断复用。

```sh
uv run --locked python g24_sample.py 9 --build
uv run --locked python g24_data.py
uv run --locked python g24_routes.py
uv run --locked python g24_links.py
uv run --locked --with torch python g24_fit.py
uv run --locked python g24_run.py 10
uv run --locked --with torch python g24_eval.py small main observe parity evidence
uv run --locked --with torch python g24_probe.py
uv run --locked --with torch python g24_conflict.py
uv run --locked --with torch python g24_learning.py
uv run --locked python g24_cases.py
uv run --locked python g24_usage.py
uv run --locked python g24_opportunities.py 23 --build
uv run --locked python g24_opportunities.py 24
uv run --locked python g24_intervention.py
bash knowledge/check24.sh
uv run --locked python g24_release.py
```

采集结束后，我把重放检查器中的循环变量显式绑定到当前迭代，消除闭包延迟读取的风险。再次遍历全部 128 份轨迹，对比修改前后动作、牌组与奖励记录。采样文件摘要一致，重新生成的终局回报文件逐字节一致。诊断脚本另对齐了事件名的 `_CARD` 后缀，并按角色核对抓取后留到终局的胜局数和抽到的总次数。
