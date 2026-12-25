# Graph 22 · 试验设计与采样诊断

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
  Training arms   • win W  |  standard W(.10+.90J²)  |  rank W(.02+.98F⁴)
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

### 把高分胜局放大，能否改变策略

三组从同一份权重出发，使用完全相同的开局、分叉、候选、探索温度、图谱和更新预算。第一组只用胜负，第二组用上面的 JoyRM 17 回报，第三组将第二组的胜局回报按角色转换成分位数。校准集来自不重叠的模拟训练开局，战士 463 场胜利，猎人 287 场胜利。参考胜局均为分叉续打，同开局可能贡献多个样本。这里没有玩家分数。

$$
F_h(r) = \frac{\#\{r_i<r\} + .5\#\{r_i=r\}}{N_h},
\qquad R_{rank}=W(.02+.98 F_h(R)^4).
$$

分位数为 50% 的胜局给 0.08125，90% 给 0.663，失败仍为零。这一变换会放大高分区间的差距，也会合并同一分位的胜局。它没有增加新的战斗信息。如果原分数无法稳定反映某个决策的影响，单靠变换可能只会放大噪声。评测用另一个固定规则 Pulse 标记高光，两套规则部分依赖同样的战斗事件，两者都欠缺真人效度验证。

### 采样和训练损失

- 64 个种子，每个角色每个种子一局。先选一个图谱支持强、原策略抽中概率偏低的菜单，再从其他菜单随机选一个。两个角色共 256 个菜单，第一幕 106 个、第二幕 82 个、第三幕 68 个。所选菜单上的 1,043 个合法选项全部尝试，含跳过。每个动作使用同一批策略随机流，环境保持原开局，决策路径可以分化。
- 复用两次随机续打，新增六次，合计 8,344 条。额外 1,043 条采用首选动作打到底，只做诊断。新采集的轨迹没有步数截断。原始轨迹另行复现，检查选牌、结果和战斗事件。前四次与后四次的分半分析只衡量重复性，八次随后全部用于训练。独立整局评测使用其他开局。
- 抓牌时温度为 1.5，混入 16% 均匀探索。每局保留自然抓牌，最多另抽取 12 个其他构筑和 24 个战斗决策。分叉的强制首动作只进入排序，每条随机续打从模拟器保存的候选记录中按塔最多取一个自由多选决策。终局回报减去同一根动作其余七次续打的均值，得到这些自由决策的优势。自然局减去同角色其他开局的均值。按角色和动作类型以均方根归一化，角色等权，自然局与续打各占一半。
- 共 8 次 Adam 更新。抓牌、其他构筑、战斗学习率分别为 0.002、0.00008、0.000025。每步检查 KL，限制关图原始分差对起点分差的回归斜率不超过 1。记录熵，不单独发放熵奖励。

$$
\begin{aligned}
L_b &= \mathbb E_b[-\min(\rho A,\operatorname{clip}(\rho,.8,1.2)A)+\beta_b D_{KL}(\pi_{old}\Vert\pi)] \\
L &= .55 L_{draft}+.20 L_{build}+.25 L_{combat}+.20 L_{rank,on}+.20 L_{rank,off}.
\end{aligned}
$$

每个动作的概率比为 $\rho$，三类 KL 系数为 $(.025,.10,.20)$。对同一菜单两个候选，令 $d$ 是八次配对回报差，$s_d^2$ 是样本方差，$n$ 是合法选项数，$p$ 是起点关图时的探索概率。分母为零时权重取零。$m_i$ 是候选分数相对起点的变化。排序分别计算开图与关图路径。

$$
\begin{aligned}
w_{ij}&=[\bar d]_+ [.5+.25n(p_i+p_j)]\frac{\bar d^2}{\bar d^2 + s_d^2/8}\\
L_{rank}&=\frac{\sum w_{ij}\operatorname{softplus}(m_j-m_i)}{\sum w_{ij}}.
\end{aligned}
$$

权重反映重复续打中差异相对噪声的大小。排序要求分差朝较优动作移动，移动量很小时，首选仍可能不变。三组的图谱保持相同，关图和加倍组只改变推理，因此本轮不能识别从训练开始移除图谱的效果。

[分叉采集](g22_sample.py) · [回放校验](g22_data.py) · [终局变换](g22_reward.py) · [批次](g22_batches.py) · [训练](g22_fit.py) · [采样统计](results/graph22-samples.json)

## 这些分叉能教会模型什么

### 两条都能赢的路线，哪条更好玩

固定开局、当前菜单和后续策略。前四次与后四次使用不同的策略随机流，同一随机流比较两个选项。每半边只在两个选项都赢时计算原规则回报的平均差。两边都能算出非零差时，记录方向是否一致。以下区间按开局聚类重采样 5,000 次，同一手里的不同牌对不当成独立样本。

| 检验 | 战士一致的牌对 | 猎人一致的牌对 |
| --- | --- | --- |
| 2 次对 2 次 | 118/236，50.0% | 84/176，47.7% |
| 4 次对 4 次 | 159/326，48.8% [42.6, 54.7] | 127/253，50.2% [45.2, 54.5] |
| 每半至少 2 次共同胜利 | 99/209，47.4% | 76/150，50.7% |
| 8 次对一次贪心续打 | 138/283，48.8% | 140/257，54.5% |

四对四中，战士只有 42/64 个开局有合格牌对，猎人只有 29/64。前半段看上去两个选项的平均绝对奖励差分别为 .0422 和 .0454。按前半段的选择，在后半段得到的平均优势约为 .0000 和 −.0011。同胜条件会筛选样本。样本量、后续策略是否能发挥新牌、终局归因本身都可能影响重复性。

[另一种重复性检验](g22_repeat.py)令 $D_r$ 为两个选项在同一个随机流下的回报差。对不同随机流 $r\ne t$ 求 $D_rD_t$ 的均值，在独立续打假设下估计的是每个牌对真实平均差的平方。再对牌对等权平均，除以单次回报差平方的平均值。若指标接近零，说明单次观察到的差异很少能在下一次续打中重现。抽样误差可能让估计值为负。

| 目标 | 战士估计与 95% 区间 | 猎人估计与 95% 区间 |
| --- | --- | --- |
| 胜负，所有牌对 | 4.6% [1.9, 7.5] | 3.7% [0.6, 7.4] |
| 原规则，至少两次共同胜利 | −2.7% [−14.2, 10.3] | 7.0% [−0.6, 14.1] |

只有胜负差的区间在两个角色上都完全高于零。不能据此认定任何构筑偏好都学不到。这里测的是给定后续策略和模拟器随机性时，单次抓牌的终局差异。

[分半检验数据](results/graph22-signal.json) · [按幕重复性](results/graph22-repeat.json)

### 只把这次选牌交给图谱

从同一出发点，找出关图、开图和加倍在贪心模式下各自会选哪个动作。用已经采集的全选项分叉比较。后续八次都用原来带图谱的训练策略，可以继续改变选牌和战斗。表格只比较发生改选的菜单，净变化为增加的局数减去失去的局数。每行共检查 64 手，优先组选择的是图谱支持与探索概率差距较大的菜单，另一组随机取自剩余菜单。

| 角色与菜单 | 开图改选 | 胜局净变化 | 高光胜净变化 | 加倍后再改选 | 胜局净变化 | 高光胜净变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 战士，优先 | 12 | +5 | +5 | 4 | 0 | 0 |
| 战士，其他 | 14 | −9 | 0 | 7 | −4 | +1 |
| 猎人，优先 | 4 | −1 | 0 | 13 | −13 | +2 |
| 猎人，其他 | 10 | +1 | 0 | 6 | −3 | −3 |
| 合计 | 40 | −4 | +5 | 30 | −20 | 0 |

开图与关图比较，只有 40 个菜单发生改选。高光胜净增加的 5 局全部来自战士优先组。加倍与开图比较，30 个菜单共 240 次配对续打，新增 13 个高光胜，同时失去 13 个高光胜。实际开局数比续打数少得多。故这里最多支持保留整局加倍对照，不支持直接加倍部署。另有 35 个原策略跳过的菜单，在当前结构下无法靠图谱单独改为拿牌。

[处理方法](g22_counter.py) · [变化、区间与贪心续打](results/graph22-counter.json)
