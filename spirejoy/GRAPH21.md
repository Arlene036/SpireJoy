# Graph 21　把图谱的影响与双塔学习分开测

**阶段性诊断**　先缩小继承的抓牌分差，再按相同预算续训战斗塔和构筑塔。下面的初始对照与训练轨迹仅用于诊断。独立测试尚未完成。上一份完整的胜率和社区抓牌分布见 [Graph 20](GRAPH20.md)。

## 1　模型与训练

### 为什么重新采样

原模型把局面编码成一组 token，抓牌头给每个候选一个分数。假设 A 比 B 高 10 分，图谱给 B 多加 2 分，仍选 A。这轮将抓牌头权重统一乘 0.30，偏置不变。关图时所有动作之间的分差等比例收缩，贪心排序应保持一致。开图时图谱的固定加分保留原单位，神经网络修正量会随抓牌头一起变化。这与把完整策略的温度调高有不同的效果。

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

  INITIALIZATION  • scale only the draft output weights by 0.30
  FIXED           • graph messages, gate, projection, mixer and prior
  TRAINABLE       • Block 4B, Block 4C and their policy heads

  Frozen JoyRM 17 • final boss combat logs and outcome → one payout
  Joint update    • clipped PPO + KL + reliability-weighted ranking
  After Adam      • project draft score scale → check KL → accept or backtrack
```

### 图谱在何处起作用

1. **构筑输入**。按已有牌及持有次序查询供需关系。第 2 层后向候选传入两种方向的消息，按方向分别求均值，增益为 128。第 3 层后再注入 10 个描述当前供需和顺序的数值。遗物和药水以原策略实体进入模型，牌图中没有遗物节点。图谱版本 v0.115.0 的 183 个节点中，v0.111.0 单人模拟器可以映射 165 个来源和 161 个候选。同名不保证跨版本行为相同。
2. **候选排序**。每个有图谱证据的候选加上 $3.5g_i + 1.5\tanh((v_i-z_i)/1.5)$。$g_i$ 描述已有牌和候选相互需要的程度，$z_i$ 是关图原始分，$v_i$ 是学习图谱信息后经共享合并层调整的分数。映射牌在训练时保持总概率，在贪心推理时保持最大分数。图谱开关不会单独改变同一手的拿牌或跳过边界。原策略仍可学跳过。这也限制了图谱对已经成型的牌组直接提出停抓建议的能力。[具体实现](g15_model.py)

### 哪些数据能进入梯度

- **自然局**。一轮用 64 个新种子，每个角色各跑一次，共 128 局。抓牌保留全部多选决策，每局另抽取最多 12 个其他构筑决策和 24 个战斗决策。
- **同状态分叉**。优先选择图谱支持强而被抽中概率较低的菜单，再在剩下的菜单中随机选一个。每手所有合法选项都试，含跳过。先验证原动作复现，然后每个选项用两条配对的策略随机流续打至终局。强制根动作只提供比较，绝不当作自然 PPO 动作。自由续打最多各采样 4 个构筑和战斗决策。
- **训练与比较**。第一阶段两组使用同一份数据。第二阶段共享新开局，各自用已经更新的双塔重新采样后再训练。图谱参数不变。两次各更新 4 步，每步检查 KL，必要时缩小步长，同时限制原始分差相对该阶段初始策略的整体回归斜率。抓牌、其他构筑、战斗的 Adam 学习率分别为 0.002、0.00008 和 0.000025。
- **图谱的范围**。训练时按温度 1.5 和 16% 均匀探索采样抓牌。图谱保持已映射候选的概率总和不变。贪心推理则保持这些牌的最高分不变。两者都不直接改变跳过与未映射选项的地位。续训可改变原始策略，早先改选也会改变后面的菜单。只有固定同一局面、同一模型时才能检验这个不变量。

### 损失

令 $b$ 为抓牌、其他构筑、战斗三种决策，权重分别为 $(.55,.20,.25)$，KL 系数分别为 $(.025,.10,.20)$。每类内按角色等权，自然与续打样本各占一半。自然局的优势为终局回报减去同角色其他开局均值。强制抓牌后的自由决策使用同一根动作的另一条续打作基线，$A_1=R_1-R_2$，$A_2=-A_1$。两部分各按角色和决策类型做均方根归一化。$\rho$ 为本次动作相对采样策略的概率比。

$$
\begin{aligned}
L_b &= \mathbb E_b\left[-\min(\rho A,\operatorname{clip}(\rho,.8,1.2)A)+\beta_b D_{KL}(\pi_{old}\Vert\pi)\right] \\
L &= .55 L_{draft}+.20 L_{build}+.25 L_{combat}+.20 L_{rank,on}+.20 L_{rank,off}.
\end{aligned}
$$

排序项只更新构筑。设两个选项在两条配对随机流中的回报差为 $d_1,d_2$，$n$ 为菜单大小，$p$ 为当前阶段初始关图策略的探索概率。两条流都打平时权重记零。$m_i$ 表示分数相对本阶段起点的变化量，开关图两路分别计算。

$$
\begin{aligned}
w_{ij} &= \left[\frac{d_1+d_2}{2}\right]_+\left[.5+.25n(p_i+p_j)\right]
\frac{(d_1+d_2)^2}{(d_1+d_2)^2+(d_1-d_2)^2},\\
L_{rank}&=\frac{\sum_{s,i,j}w_{ij}\operatorname{softplus}(m_j-m_i)}{\sum_{s,i,j}w_{ij}}.
\end{aligned}
$$

最后一项降低两次续打意见相反的样本权重。排序约束的是分差变化，原本落后很多的牌即使改善仍可能排不到第一。第一阶段与第二阶段都没有真人动作损失、指定牌名加分或图谱服从奖励。

[采样](g21_collect.py) · [核对概率及结算](g21_data.py) · [批次与优势](g21_batches.py) · [训练](g21_fit.py)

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

## 2　先测图谱是否推得动，再测改选的后果

[第一组对照](results/graph21-initial-probe.json)不进行任何训练，固定 941 手。只缩小原抓牌头的分差，开图时战士 63 手、猎人 44 手改选，关图时两边都是零。原模型开关图谱改选 61 手，缩放后 166 手。增量 105 是两种改选数的差，和两个开图模型彼此不同的 107 手是两个统计量。

### 反对图谱，还是分差过大

[逐手拆解](results/graph21-initial-gaps.json)先排除 53 手未完全映射的菜单。剩余 888 手中，原策略 158 手选择跳过，135 手各牌图谱支持相同，230 手本来就选图谱最高支持牌，只有 365 手的首选与图谱推荐方向确实不同。固定这 365 手，用同一套规则比较。

| 处理 | 只加固定项改选 | 修正使其改回 | 修正又促成改选 | 最终改选 | 最终拿最高支持牌 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原分差 | 45 | 7 | 22 | 60 | 57 |
| 分差缩至 30% | 121 | 3 | 47 | 165 | 158 |

只有 7 手直接项已经足以改选、网络修正却又推回原选。另有 22 手是修正帮助完成改选。这是排序层面的现象。它不等于两个训练目标的梯度互相抵消，更不能证明图谱的选择一定有利。

以第 718 手为例，谋划专家相对早有准备的落后幅度，原策略关图为 10.08，开图后为 8.15，缩放后开图为 0.85。首选仍是早有准备。在第 712 手，缩放后却把斗篷与匕首改成毒雾。固定题里谋划专家只出现 8 次、腐蚀波 9 次、杂耍 11 次，缩放前后均未入选。固定题的用途是检验分数和决策，抓取分布仍看整局。

### 分叉的训练信号

[首批 128 局](results/graph21-data-start.json)中 256 手全部复现原选择的后续轨迹。1,043 个合法选项各跑两条独立策略随机流，合计 2,086 条。28 手战士、48 手猎人各选项全输，另有 21 手战士、12 手猎人各选项全赢。只看胜负，143 手有可区分的平均回报。使用终局规则后增至 180 手。仅靠这一项无法从全输的 76 手中学习哪个选择比较好。

[训练内配对比较](results/graph21-initial-alignment.json)只取加图后会改选的菜单。每个选项先在两次续打中取均值，再按开局等权配对，括号为按开局重采样 5,000 次的 95% 区间。战士 26 手来自 24 局，图谱改选相对关图原选的胜率差 +3.1 个百分点（−8.3 至 +15.6）。猎人 14 手来自 14 局，差 −3.6 个百分点（−17.9 至 +10.7）。这些菜单经过选择且已经用于拟合，两组均不足以证明改选改善通关。

### 从真人录像核对能观测到什么

- [CS青木的猎人实战，43:28–43:38](https://www.bilibili.com/video/BV1arVm6oERw/?t=2608)。画面中能看到弃牌选择包含战术大师+，费用从 0 变 2，随后降到 1 和 0，格挡从 39 增到 53、64。可见的格挡增加不能证明同量伤害被挡住。模拟统计将回费、花费、打出格挡和实际吸收分开，战果只认账本能归到这次消费的命中或吸收。
- [一件绯红披风的战士实战，30:02–30:10](https://www.bilibili.com/video/BV1RzdJBXEH1/?t=1802)。同回合出现痛殴、选牌和后续命中。仅凭画面无法区分同名副本和同一实例再次使用。模拟器要求同一原牌实例在同回合两次主动打出且都命中，再分开记录中间是否抽回、此前是否主动消耗过其他原牌。

两个片段帮助定义检查方法。它们不提供玩家喜好标签，不能替代盲评，没有进入任何训练数据。[诊断实现](g21_observe.py)
