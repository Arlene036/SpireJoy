# Graph 15　图谱影响选牌后，策略学到了什么？

模型已完成训练。941 道固定题中，权重 5 改变了 37 道题的首选。把两个模型都关图后，与本轮无图训练的策略只差两题。整局测试仍在进行。

## 1　图谱究竟在哪一步改变选牌

三个组件各有职责。双塔策略给出动作，知识图谱只在抓牌时提供已有牌与候选之间的关系，JoyRM 17 在一局结束后独立打分。战士和猎人共用参数。保留原始卡牌身份、升级、数量、遗物、药水、楼层、Boss 和合法动作。图中每个方括号表示一个实体、动作或注明的特征。十维关系向量附在候选牌上，不占用额外的牌位。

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

  Frozen JoyRM 17 • final boss combat logs and outcome → one payout
  Joint update    • clipped PPO + KL + fork ranking on draft scores
```

双塔的第 4 层各自做自注意力，Q、K、V 都由归一化后的当前序列投影得到。没有额外的流派查询 token。构筑塔和战斗塔的第 4 层、归一化和读出头一起更新。前 3 层参数冻结，梯度仍可穿过第 3 层回传给有向边权重。图谱对抓牌以外决策的影响来自之后的牌组变化和共享训练。

### 两条可分别关闭的图谱路径

[图谱](knowledge/README.md)按仍在牌组中的组件、获得顺序和未满足的功能组查询。v0.115.0 的 183 个节点，在单人 v0.111.0 模拟器中有 165 个可作来源、161 个可作候选。相同名字不能保证跨版本行为完全相同。遗物仍以实体进入策略，牌图本身没有遗物节点。

- **直接项**。每个候选用四个值计算支持度。$d$ 是已有组件需要该候选时最大的缺口 $1/(1+n)$，$n$ 为同组已有供给数。$a$ 是相关来源在持有顺序里的最大系数。$b$ 是候选各需求组已有 $n$ 张供给时最大的 $n/(n+2)$，$c$ 是已覆盖比例。没有匹配的值为零。各峰值可来自不同组，不能据此确认整套已成型。
- **学习项**。[第 3 层前](g10_edges.py)分别汇总已有牌需要候选、候选需要已有牌两种方向的消息。[第 4 层前](knowledge/adapter.rs)加上门控投影。共享的 [22→2 线性层](g12_model.py)读入 10 个关系字段、10 个相对均值偏差、分数落差和图谱引起的位移，调整移动量。没有专门给某一张牌设置偏好。

令 $z_i$ 是关闭图谱时的打分，$v_i$ 是仅由可训练图谱网络调整后的打分，均为除温度之前的值。对有关系证据的选项计算

$$
g_i=\tfrac14[d_i(1+a_i)+b_i(1+c_i)],\qquad
\Delta_i=\lambda g_i+1.5\tanh((v_i-z_i)/1.5).
$$

没有命中的牌 $\Delta_i=0$。只要有一张牌命中，所有已映射的合法候选牌都参与相对排序。未映射的牌和跳过不动。若整手没有关系，或只有一张牌有映射，直接沿用原排序。令 $M$ 为已映射的候选集合，$T=1.5$，$u_i=(z_i+\Delta_i)/T$。对 $i\in M$ 使用

$$
s_i=u_i+\log\sum_{j\in M}\exp(z_j/T)-\log\sum_{j\in M}\exp u_j.
$$

其余动作 $s_i=z_i/T$。训练时 $p_i=.84\,\mathrm{softmax}(s)_i+.16/n$，$n$ 为本次合法动作数。[贪心解码](knowledge/guide15.rs)用组内最大值代替对数和。这样图谱开关不改变同一手的拿牌与跳过边界。后续牌组、可见菜单和原策略参数都可能变化，整局跳过率仍会变化。

### 训练数据与优化目标

[采样](g15_collect.py)使用共同的 split14 起点，保留两塔已有的训练历史，将本轮图谱增量置零。每局从原策略不太看好但图谱支持的选项中取分歧最大的菜单，再从剩余菜单随机取一处。每处对包括跳过在内的所有合法选择分叉，用同一冻结策略接手后续选牌、商店与战斗。四条策略随机流共用原开局，第一条中的原选择必须复现原路径。没有把四次续打当成四个独立开局。强制选择只进排序项。无图训练组也共用这批菜单，因此只能隔离本轮图谱输入。

[优化器](g15_fit.py)先用采样时的关图父策略核对行为概率。然后仅用训练菜单，取使两个角色各自抓牌平均 KL 都不超过 .020 的最大候选权重。直接加权是更新的第一步。PPO 分母始终使用实际采样分布，分子按当前权重重新计算。决策概率按角色和模块单独加权。


$$
\begin{aligned}
L_{\mathrm{PPO}}&=\sum_b w_b\mathbb E_b[-\min(\rho A,\operatorname{clip}(\rho,.8,1.2)A)+\beta_b D_{\mathrm{KL}}(p_{old}\Vert p)]\\
d_{ij}&=\max(0,\bar R_i-\bar R_j)\left[.5+.25n(p_i^{old}+p_j^{old})\right]\\
m_i^a&=s_i^a-\operatorname{stopgrad}(s_{i,0}^a)\\
L_a&=\frac{\sum_{s,i,j} d_{ij}\operatorname{softplus}(m_j^a-m_i^a)}{\sum_{s,i,j}d_{ij}}\\
L&=L_{\mathrm{PPO}}+.20L_{on}+.20L_{off}.
\end{aligned}
$$

$\rho$ 为所选动作的新旧概率比。优势 $A$ 用同一角色其他开局的平均回报作基线，按角色和模块缩放到单位均方根。抓牌、其余构筑、战斗三路的 $w=(.55,.20,.25)$，$\beta=(.025,.10,.20)$，KL 上限为 .045、.005、.0015。非抓牌决策的温度为 1。每组尝试四步全批 Adam，超出预算就回退步长，最小可到零。

$\bar R_i$ 是四次续局的平均终局回报。排序损失鼓励真实续打更好的动作相对起点向上移动。$n$ 是合法动作数。权重中有一个与原策略无关的部分，让原本不看好的选项也能传回梯度。开图和关图路径各占一半，使用混入均匀探索前的温度分数。训练每步记录开关图谱的首选、反转边后的首选、概率变化、梯度和跳过误差。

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

### 训练时模型用了多少图谱

[训练记录](results/graph15-training.json)共 128 局自然策略模拟，两个角色各 64 局。核对 24,818 次实际决策。入选 2,427 个抓牌、1,515 个其他构筑、3,072 个战斗决策。256 个分叉点覆盖 1,030 个合法动作及 4,120 次续打。其中 455 个动作在不同策略随机流中胜负不一。230 个菜单有 JoyRM 回报差异，195 个有胜率差异。

每列都是在同一批自然菜单上冻结当步模型，移除完整图谱输入后改变首选的次数。第 0 步已打开直接项，学习项为零。整行都使用相同的初始行为概率作为 PPO 分母。

| 训练组 | 权重 | 第 0 步 | 第 1 步 | 第 2 步 | 第 3 步 | 第 4 步 | 末步抓牌 KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 无图 | 0 | 0 | 0 | 0 | 0 | 0 | .00263 |
| 弱图谱 | 1 | 30 | 83 | 61 | 59 | 68 | .01106 |
| 主实验 | 3.5 | 99 | 98 | 68 | 61 | 61 | .00756 |
| 纯胜负 | 3.5 | 99 | 96 | 64 | 57 | 55 | .00896 |
| JoyRM 16 | 3.5 | 99 | 95 | 70 | 57 | 57 | .00809 |
| 加强训练 | 5 | 146 | 131 | 92 | 84 | 76 | .01318 |
| 加强训练，纯胜负 | 5 | 146 | 121 | 88 | 78 | 76 | .01429 |

主实验选择 3.5 时，两个角色初始抓牌 KL 分别为 .0170、.0109。权重 4 时战士为 .0219，超过初始校准线。看到更新过程抵消了部分影响后，在查阅正式评测结果前，另做[权重 5 的压力测试](g15_high.py)，放宽初始校准线，仍遵守整轮抓牌 KL 上限 .045。每组都完成了四次更新。训练和模拟端在 [568 项开关核对](results/graph15-parity.json)中首选一致，未取整分数最大绝对误差小于 .000012，这些核对包含相同起点和不同模型。

## 2　评测口径

主实验、纯胜负、本轮无图训练、同一模型关图各按每个角色 1,000 个新开局配对。追加实验使用相同的 128 个开局。Pulse 为独立规则高光，不能替代真人爽感。

## 3　图谱知识和构筑能力

### 941 个固定菜单和 425 组构筑对照

[固定题结果](results/graph15-probe.json)按同一份牌组、金币、血量、遗物、候选进行开关测试。角色内另构造 425 组对照，将相同候选放到同幕、大小接近且图谱支持不同牌的两套牌组中。若两张牌的相对打分朝对应牌组支持的方向移动，记为方向一致。两边都实际首选各自受支持牌，是更严格的检验。这里可测图谱敏感性，无法证明推荐本身正确。

| 策略 | 战士关图改选 / 482 | 猎人关图改选 / 459 | 方向一致 / 425 | 两边都选中 / 425 |
|---|---:|---:|---:|---:|
| 主实验关图 | — | — | 223 | 12 |
| 仅保留学习项 | 16 | 6 | 146 | 5 |
| 仅保留直接项 3.5 | 29 | 13 | 324 | 30 |
| 权重 1 训练 | 19 | 7 | 227 | 18 |
| 权重 3.5 训练 | 15 | 7 | 263 | 17 |
| 权重 5 训练 | 24 | 13 | 312 | 31 |
| 权重 3.5 训练，推理时升至 7 | 38 | 18 | 347 | 38 |

- **连接有影响**。主实验将关系错配给相邻候选后，45 题首选改变。单独反转第 3 层前的有向消息只有 2 题改变，只反转关系摘要中拿牌次序也只有 2 题改变。两个角色差异很大，这两种反转都只影响了战士。
- **学习项会抵消直接项**。单独保留学习项时，425 组中的方向一致数低于关图。不能把开图以后全部变化归功于训练出的推理能力。
- **移除图谱后很少迁移**。主实验与无图训练组都在关图时比较，首选只差 2/941 题。权重 5 也只差 2 题。这个观察只测首选和本轮增量，不排除置信排序改变，或共同起点已学到相关关系。

## 4　遇到的问题和修正

### 分叉信号为什么不稳

[拆半核对](results/graph15-streams.json)将每个菜单的四条策略随机流拆为前两条和后两条。同一对选项，两半都能分高低时，战士 318/601、猎人 220/412 对的终局回报方向一致。多个比较来自同一个开局，不能当成独立样本。455/1,030 个动作出现过不同胜负，评估单次改选时尤其要谨慎。

[训练分叉复核](results/graph15-association.json)只取两张都有映射且支持度不同的牌。表中比较图谱支持度更高的牌与另一张牌的四次平均回报。分差按原策略除温度前的分数计算。只看原策略排序与图谱排序不一致的情况。

| 角色 | 原策略分差 | 图谱支持项更好 | 更差 | 持平 | 平均回报差 |
|---|---|---:|---:|---:|---:|
| 战士 | ≤1.5 | 18 | 18 | 1 | +.0037 |
| 战士 | >1.5 | 57 | 73 | 14 | −.0080 |
| 猎人 | ≤1.5 | 9 | 2 | 13 | +.0337 |
| 猎人 | >1.5 | 38 | 61 | 37 | −.0150 |

一半分叉点特意覆盖父策略看低、有图谱支持的选项，延续策略也来自父模型。这里观察到的逆向差异可能来自选择偏差、父模型不会接着构筑、事件奖励遗漏，或图谱本身过宽。仅靠加大固定权重无法区分这些解释。要验证按分差调节权重，应保留新开局，单独比较固定强度与仅在接近时增加强度。

### 旧轨迹上的评分检查

[重算](results/graph15-reward.json)沿用 48 个出现分歧的菜单、192 个合法续局。战士 77 个胜利分支中 43 个上调，猎人 87 个中 82 个上调。互补为零的胜利分支分别由 28 降到 17、12 降到 0。没有达到满分。这批开发样本包含特意复核的生成牌案例，不能用作独立验收。训练样本中两版奖励在 1,560 对比较里有 107 对反序，其中 94 对的总胜场相同。只靠分值变高无法说明模型体验改善。

### 复现与离线运行

在 `spirejoy/` 下使用相同本地输入、空的输出目录。需要已有父策略、原始私有采样模板、单人映射、隔离的 Apple Silicon 推理构建和 JoyRM 16 复核数据。公开仓库提供代码和聚合结果。游戏文件、原始模拟记录、个体反馈和本地模型权重没有上传。

```sh
uv run --locked python joy17_rewards.py
uv run --locked python g15_collect.py build
uv run --locked python g15_build.py
uv run --locked python g15_collect.py 8
uv run --locked python g15_data.py
uv run --locked python g15_signal.py
uv run --locked python g15_bias.py
uv run --locked --with torch python g15_fit.py
uv run --locked --with torch python g15_high.py
uv run --locked python g15_run.py 9
uv run --locked --with torch python g15_probe.py --verify
uv run --locked --with torch python g15_probe.py
uv run --locked python g15_eval.py --subset
uv run --locked python g15_eval.py
uv run --locked python g15_eval.py --evidence
bash knowledge/check15.sh
bash runs/graph/python-gates.sh
uv run --locked python g15_release.py
```

本机解压完整包后，`menus.html` 可离线浏览固定局面。下列命令以相同模拟器开局对比两种图谱强度与关图。示例编号只是开局编号，不保证胜负。输出为独立评分模型的结果，不会写入游戏助手。

```sh
uv run --no-project python play.py Silent 105303000 --policy guide
uv run --no-project python play.py Silent 105303000 --policy boost
uv run --no-project python play.py Silent 105303000 --policy off
uv run --no-project python play.py Ironclad 105303000 --policy guide --prior 7
```
