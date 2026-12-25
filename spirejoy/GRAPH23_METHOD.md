# Graph 23 · 分开探索，联合训练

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
  Training arms   • win W  |  guide and joint W(.02+.98F⁴)
  Joint update    • clipped PPO + KL + reliability-weighted ranking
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

### 分开探索要解决什么问题

如果一个构筑决策有潜力，但后续战斗恰好打错，模型会把这次失利也记在构筑上。反过来，战斗策略也会受到后续抓牌的影响。固定搭档的决策方式，可以减少其中一种随机性。这个方法也可能回避真正的难点，特别是需要两边一起改变的慢启动玩法。

| 组别 | 分叉后构筑探索时 | 分叉后战斗探索时 | 终局训练回报 |
| --- | --- | --- | --- |
| guide | 战斗取首选 | 构筑取首选 | 分位加权 |
| win | 战斗取首选 | 构筑取首选 | 胜负 |
| joint | 战斗也探索 | 构筑也探索 | 分位加权 |

自然对局保持两边都探索。每一组、每一步共同更新两座塔，战士与猎人等权。guide 和 win 使用完全相同的模拟数据。joint 与 guide 的起始权重、分叉菜单、环境、分叉后模拟次数、每塔提供 PPO 数据的局数、学习率和更新步数相同。两种采样方式的独立随机流数量和实际保留的多选动作数可能不同。

校准集来自不重叠的模拟训练开局，战士 463 场胜利，猎人 287 场胜利。参考胜局均为分叉续打，同开局可能贡献多个样本。这里没有玩家分数。

$$
F_h(r) = \frac{\#\{r_i<r\} + .5\#\{r_i=r\}}{N_h},
\qquad R_{rank}=W(.02+.98 F_h(R)^4).
$$

分位数为 50% 的胜局给 0.08125，90% 给 0.663，失败仍为零。这一变换会放大高分区间的差距，也会合并同一分位的胜局。它没有增加新的战斗信息。如果原分数无法稳定反映某个决策的影响，单靠变换可能只会放大噪声。评测用另一个固定规则 Pulse 标记高光，两套规则部分依赖同样的战斗事件，两者都欠缺真人效度验证。

### 采样和训练损失

- 64 个种子，每个角色每个种子一局。先选一个图谱支持强、原策略抽中概率偏低的菜单，再从其他菜单随机选一个。两个角色共 256 个菜单，第一幕 106 个、第二幕 82 个、第三幕 68 个。所选菜单上的 1,043 个合法选项全部尝试，含跳过。每个动作使用同一批策略随机流，环境保持原开局，决策路径可以分化。
- 记 $B_r$ 为构筑采样、战斗取首选的终局回报，$C_r$ 反之，$D_r$ 为两边都采样。每个根动作下，分开探索使用 $B_1,B_2,C_1,C_2$，同时探索使用 $D_1,D_2,D_3,D_4$。每组 4,172 条。另有 1,043 条两边都取首选的续打，只作诊断。序号相同的续打按决策步数共用随机流，取首选也消耗一次随机数。路径分开后，同一步可能对应不同场景。
- 抓牌采样用温度 1.5，混入 16% 均匀探索。其他类型按策略分布抽样。自然局保留抓牌，最多另取 12 个其他构筑、24 个战斗决策。自然局优势为该局终局回报减去同角色其他开局的均值。强制根动作只参与排序。
- 分开探索的构筑塔用 $B_1-B_2$ 为第一条续打的优势，第二条取相反数。战斗塔同理使用 $C_1-C_2$。同时探索时，两边使用 $D_1-D_2$ 及相反数。每条轨迹每个采样塔从记录的决策里随机取至多一个多选动作。另一塔的固定决策不能进入 PPO。分角色和动作类型以均方根归一化，自然局与续打各占一半。
- 根动作单独排序。分开探索给每个动作两个估计 $Q_1=(B_1+C_1)/2$ 和 $Q_2=(B_2+C_2)/2$。同时探索用 $Q_1=(D_1+D_3)/2$ 和 $Q_2=(D_2+D_4)/2$。按同一菜单下两个动作的配对差 $d_r=Q_r(i)-Q_r(j)$ 计算排序权重。全程不使用事后最好的续打作为目标。

- 共 8 次 Adam 更新。抓牌、其他构筑、战斗学习率分别为 0.002、0.00008、0.000025。每步检查 KL，限制关图原始分差对起点分差的回归斜率不超过 1。记录熵，不单独发放熵奖励。

$$
\begin{aligned}
L_b &= \mathbb E_b[-\min(\rho A,\operatorname{clip}(\rho,.8,1.2)A)+\beta_b D_{KL}(\pi_{old}\Vert\pi)] \\
L &= .55 L_{draft}+.20 L_{build}+.25 L_{combat}+.20 L_{rank,on}+.20 L_{rank,off}.
\end{aligned}
$$

每个动作的概率比为 $\rho$，三类 KL 系数为 $(.025,.10,.20)$。对同一菜单两个候选，令 $d$ 是两个配对回报差，$s_d^2$ 是样本方差，$n$ 是合法选项数，$p$ 是起点关图时的探索概率。分母为零时权重取零。$m_i$ 是候选分数相对起点的变化。排序分别计算开图与关图路径。

$$
\begin{aligned}
w_{ij}&=[\bar d]_+ [.5+.25n(p_i+p_j)]\frac{\bar d^2}{\bar d^2 + s_d^2/2}\\
L_{rank}&=\frac{\sum w_{ij}\operatorname{softplus}(m_j-m_i)}{\sum w_{ij}}.
\end{aligned}
$$

权重反映重复续打中差异相对噪声的大小。排序要求分差朝较优动作移动，移动量很小时，首选仍可能不变。三组的图谱保持相同，关图和加倍组只改变推理，因此本轮不能识别从训练开始移除图谱的效果。

[实验设计](GRAPH23_PLAN.md) · [分叉采集](g23_sample.py) · [回放校验](g23_data.py) · [批次](g23_batches.py) · [训练](g23_fit.py) · [排名迁移测试](g23_cross.py) · [采样统计](results/graph23-samples.json)

### 怎样区分推理影响和训练后的保留

[固定局面检验](g23_retention.py)先在更新前的同一个模型上各跑一次开图和关图推理。只取首选不同的局面，称原本开图时的首选为 A，原本关图时的首选为 B。随后关闭各训练组的图谱，记录它们选择 A、B 或其他动作的次数。另计分开探索组和纯胜负组各自独有的 A，以及它们共有的 A。这组结果可以检验这次微调是否留下了额外的决策变化。它无法证明模型内部没有图谱知识，无法消除起点模型已接触图谱的影响，也没有把 A 当成正确答案。固定面板有战士和猎人各 24 个模拟开局，同一开局的决策相关。

对实际参与训练的 256 个菜单，单独找出相同定义下的 A 与 B。用该菜单的四条续打比较两者得到的分位回报均值，再用另外封存的双方都取首选的续打比较。两条路线除根动作外都使用同一套带图谱的起始策略，后续状态允许分化。前者用于确定训练排序方向，后者给出同局面下特定执行方式的结果。两边分差非零时比较方向。这个统计是每个冲突计一次，不包含训练中的置信权重、其他候选对或 PPO 项。遇到平局单列，不以胜者补齐。

### 怎样读训练诊断

[第一步重放](g23_interference.py)复用实际保存的梯度，将总梯度拆为加权排序梯度和剩余项。第一个更新点新旧参数一致，KL 梯度为零，剩余项对应 PPO。余弦接近零表示方向接近正交，强负值才支持明显冲突。构筑塔中只对排序有非零梯度的共享参数计算第二组余弦。恢复相同参数和 Adam 初始状态，依次计算原提案及限制读出斜率之后的排序损失，并和真实训练日志核对。另试只用排序梯度和先去掉读出尺度方向的梯度。两次都仅作诊断，不保存新策略。

[续打对照](g23_cross.py)在同一个根动作上依次比较双方取首选、只在构筑时抽样、只在战斗时抽样、双方抽样。每种抽样条件只取配对的前两条随机流。先平均同一动作的重复，再在菜单内等权平均动作，最后在开局内等权平均两个菜单。对每个角色分别按 64 个开局配对重采样 5,000 次。另用 [构筑细分](g23_split.py) 的第一条流增加两种条件，仅在奖励抓牌时抽样和仅其他构筑决策抽样。这个附加检验覆盖每个动作各一次，不进入拟合。两类决策数量、探索分布均不同，结果不能解释为单次决策的潜在价值。

[独立评测](g23_eval.py)按开局配对。Pulse 的三个维度分别侧重爆发、运转和连招，在角色内按固定参考分位进行分段线性归一。综合分取三者最大值的 70% 加三者总和的 10%。高光线采用旧参考胜局的第 75 百分位，战士约 0.7694，猎人约 0.7559。这个阈值只在旧参考样本上由分位数确定，新局的高光率可以变化。Pulse 与 JoyRM 都依赖战斗事件。新评测和旧规则都无法代替对构筑体验的独立真人评价。[参考文件](results/pulse-knots.json) · [评测规则](pulse_reward.py)
