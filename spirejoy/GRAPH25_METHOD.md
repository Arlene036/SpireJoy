# Graph 25 · 后面的联动怎样影响第一手选牌

## 人类玩家能看到的证据

本轮重看了此前保存在本机的两段 B 站真人实况静音片段。区间根据原视频播放器时间定位，片段首帧和视频关键帧可能略有偏移。两段在之前的研究中出现过，不能算作新增的独立人类样本。只核对屏幕上显示的事件，不推测发言、主观打分或屏幕外辅助。

- [CS青木的猎人实况，约 43:28–43:34](https://www.bilibili.com/video/BV1arVm6oERw/?t=2608)。第 8 回合，玩家血量 3/76。弃牌界面出现时能量为 0，确认前选区内有两张牌。随后能量显示为 2，格挡 39。到敌方回合前能量已回到 0，格挡变为 64。画面能支持资源回补后又花掉的判断。无法据此断言新增的 25 点格挡全部由回费产生，或全部用来抵挡来袭伤害。
- [一件绯红披风的战士实况，约 30:01–30:08](https://www.bilibili.com/video/BV1RzdJBXEH1/?t=1801)。第 4 回合，痛殴在出牌区出现，右侧敌人生命变成 198/419。随后在三张候选里能看到同名牌，又在手牌中出现。第二次出现出牌画面时，能看到两个 43，敌人生命为 106/419。一次打出可以伴随多个数字，录像无法认证同一实例。

由此保留两种诊断。猎人依次核对回费、后续花费、有效伤害或实际挡伤。战士分开计数消耗、压缩后的活跃牌池、同回合再次主动打出同一张原牌且前后均造成有效伤害。另报重复出牌前观测到和没有观测到常规重抽的场次。缺少抽牌记录时不推断具体回手机制。视频、真人操作、评分和弹幕均未作为学习样本，也不参与卡牌加分。

## 模型结构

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
  Training arms   • win W  |  guide and credit W(.02+.98F⁴)
  Joint update    • clipped PPO + KL + two-stage ranking (root uses E[U] in credit)
  After Adam      • project draft score scale → check KL → accept or backtrack
```

### 图谱在何处起作用

1. **构筑输入**。按已有牌及持有次序查询供需关系。第 2 层后向候选传入两种方向的消息，按方向分别求均值，增益为 128。第 3 层后再注入 10 个描述当前供需和顺序的数值。遗物和药水以原策略实体进入模型，牌图中没有遗物节点。图谱版本 v0.115.0 的 183 个节点中，v0.111.0 单人模拟器可以映射 165 个来源和 161 个候选。同名不保证跨版本行为相同。
2. **候选排序**。每个有图谱证据的候选加上 $3.5g_i + 1.5\tanh((v_i-z_i)/1.5)$。$g_i$ 描述已有牌和候选相互需要的程度，$z_i$ 是关图原始分，$v_i$ 是学习图谱信息后经共享合并层调整的分数。映射牌在训练时保持总概率，在贪心推理时保持最大分数。图谱开关不会单独改变同一手的拿牌或跳过边界。原策略仍可学跳过。这也限制了图谱对已经成型的牌组直接提出停抓建议的能力。[具体实现](g15_model.py)


## 训练干预

沿用[同一套 JoyRM 17、校准值与 PPO](GRAPH24_METHOD.md)。胜负为 $W$。整局结束后，两场最终 Boss 战的输出、供需、协同、兑现、资源转化、核心复用及六种风格中最高一项构成 $J$。回报 $R=W(0.1+0.9J^2)$。按角色与独立模拟参考胜局比较，胜局分位为 $F_h$。训练用 $U=W(0.02+0.98 F_h(R)^4)$。规则没有读取图谱或策略打分。验收仍用固定 Pulse，与 JoyRM 共享部分战斗证据。两者都没有经过独立真人体验验证。

第一手尝试每个合法动作 $i$，包含跳过。选定后续一手再试遍 $n_i$ 个选项。首选续打记为 $g$，各后续动作记为 $j$。这些都是从同一开局存档恢复，随后由冻结的起点策略接管。后续菜单按原图谱在最多四个位置里选择，位置本身只能在离线采样时看到，策略输入不含未来信息。

沿用上一轮的混合策略，先有一半概率走首选，另一半从所有合法选项均匀抽取，也可能抽中首选。以下直接计算精确期望，不再额外抽样。

$$
w_i=\frac{W_{ig}}{2}+\frac{1}{2n_i}\sum_j W_{ij},\qquad
u_i=\frac{U_{ig}}{2}+\frac{1}{2n_i}\sum_j U_{ij}.
$$

没有后续选择时使用原路线的 $W,U$。当首选会输、后面四个选项只有一个取得满分胜利时，$w_i=u_i=1/8$。该路线不会获得一次满分的训练权重。

第一手的胜率差额依然是 $[w_i-w_k]_+$。只有质量差额不同。

$$
\begin{aligned}
d^{24}_{ik}&=W_{ig}W_{kg}[U_{ig}-U_{kg}]_+ \\
d^{25}_{ik}&=[u_i-u_k]_+
\end{aligned}
$$

本干预同时改了两点。后续备选的效用传回第一手，且首选续打失败的动作也参与比较。新信号带有生存因素，可能与胜负项重叠。单次对照不能分清两个改动各自的贡献。所有后续动作的质量仍按原方式比较。两组只有排序目标不同，PPO 用同一批自主决策。强制尝试的动作只作排序依据。

每手的有向差额除以不同动作对数，按角色和层次分别归一。胜率与质量分别占排序权重的 30% 和 70%。纯胜负组只用胜率。每层与每角色等权。对动作分数相对训练起点的变化 $m_i$ 最小化

$$
L_{rank}=\sum_{i,k}a_{ik}\log(1+\exp(m_k-m_i)).
$$

两条路径分别在正常开图和关图状态计算排序。抓牌、其他构筑、战斗分项均使用裁剪 PPO 和各自的 KL 惩罚。

$$
L=.55 L_{draft}+.20 L_{build}+.25 L_{combat}+.20 L_{rank,on}+.20 L_{rank,off}.
$$

## 如何解释诊断

1. [训练分支分析](g25_signal.py)将可救回定义为首选会输且至少有一条后续分支获胜。每个第一手选项只计一次。有多个可赢分支时，跳过、关联牌和高光三个集合可能重叠。关联仅指持有首牌时两者在图谱有任一方向的边。只看同场出牌不能证明互补。直接传递还须有可核对的资源来源。多张同名牌不保证跨战身份相同。
2. [更新与首选](g25_transfer.py)比较抓牌头、其他构筑参数及战斗参数的初始梯度与训练后的实际变化。初始排序直接支持的选项由对比矩阵行和减列和最大者决定，平分并列。这个方向还没有通过神经网络参数和优化器。独立检查完整策略在同一手上的真实选择。
3. [其他续法](g22_data.py)取原 8 条随机流的第 5 至 8 条。它们从同一第一手动作接续，但让后续策略按原采样规则自由行动。检验结论在另一种操作下是否保持。它们不是新开局，不等于重新训练后的策略接管，更不能作真人体验标签。按开局重抽 5,000 次。
4. [实战核对](g25_evidence.py)追踪抽牌、回费、弃牌触发、生成等来源到原牌的直接资源路径。只保留有有效自方命中或实际吸收伤害的接收者。牌到牌要求两个不同原实例，按名字匹配跨战复现。遗物要求模拟器记录的唯一来源 ID，未绑定的来源不作推断。三张原牌要求三个不同实例、两条依次发生的直接关系。重复的配合按一场胜局计一次，不为多个伤害数字重复计数。未覆盖的被动增幅和间接影响无法排除。
5. [终局评测](g25_eval.py)使用新开局，每角色 1,000 个。每次重抽在两个 500 种子区间内分别取样，保留相同种子跨角色、跨模型配对。区间只衡量开局波动。每组只有一个训练检查点。合法出牌复核只分析抓过并带到终局的获胜局，未观察到合法机会不能作为策略拒绝出牌的证据。

### 分歧如何核对

[分歧分析](g25_conflict.py)只看起点模型在开图与关图时首选不同的菜单。在训练前固定这两个动作，分别记作 $a_G$ 和 $a_0$。对每个动作取已经保存的终局结果，比较 $V(a_G)-V(a_0)$。第一手分别报告贪心、混合续法、其他随机流。后续手只使用图谱选中的训练位置，剔除仅随机组见到的位置。

对每组训练后的策略，关图取原始分 $z$。定义一手上的分差为 $D=z(a_G)-z(a_0)$。比较更新前后的 $D$、Graph 25 与纯胜负组的 $D$、Graph 25 与 Graph 24 的 $D$。正值代表相对靠近图谱，首选未必改变。差值绝对值在 $10^{-6}$ 内计作持平。这些是同一模型内部的排序证据，不是新的开局测评。训练同时受到其他样本和损失项影响，单手的相反移动无法定位到某个梯度。

### 复核入口

从项目的 `spirejoy` 目录运行。复训依赖本地已锁定的起点权重、Graph 24 的全动作分叉存档、校准胜局、其他随机流、配套模拟器和事件观察器。Git 保存源码和结果摘要，复训所需存档未随仓库分发。离线包可直接跑已训练的策略、核对终局奖励和浏览固定局面。

```sh
uv run --locked python g25_signal.py
uv run --locked --with torch python g25_fit.py
uv run --locked python g25_run.py 7 win guide
uv run --locked python g25_run.py 4 credit
uv run --locked --with torch python g25_probe.py
uv run --locked --with torch python g25_transfer.py
uv run --locked --with torch python g25_eval.py parity
uv run --locked python g25_eval.py main observe
for arm in win guide credit
do
    uv run --locked python g25_eval.py legal "$arm" 4
done
uv run --locked python g25_eval.py usage
uv run --locked python g25_evidence.py
uv run --locked python g25_cases.py
uv run --locked python g25_release.py
```

`credit` 是本轮策略，`guide` 为保留的原质量对照，`win` 为只按胜负训练的对照。三者用了相同的图谱和父模型。回放程序兼容旧包，无参数会选择 `guide`，运行本轮请指定 `--policy credit`。离线包内可查阅 `examples.json` 的同开局高光增减样例与 `plays.json` 的实战记录。样例用于解释统计口径，不能推断频率。
