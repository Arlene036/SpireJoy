# Spire Toy RLHF · 三个组件

[构筑图谱](https://arlene036.github.io/spire-joy-graph/) · [网页源码](https://github.com/Arlene036/spire-joy-graph) · [JoyRM 16 评测基线](../JOY16.md)

[训练与实测](../GRAPH16.md) · [训练记录](../results/graph16.json) · [固定题](../results/graph16-probe.json) · [分叉结果](../results/graph16-suffix.json) · [一致采样测试](../results/graph16-aligned.json)

## 训练与评测

两个角色共用模型。构筑塔决定拿哪张牌和是否跳过，战斗塔在战斗时出牌。训练每一步都核对图谱的梯度、首选变化、概率变化和反转边的影响。

| 组件 | 入口 | 职责 |
|---|---|---|
| 策略 | [联合训练](../g16_fit.py) · [模拟](../g16_run.py) | 更新构筑塔和战斗塔的最后一层与输出头。 |
| 奖励 | [JoyRM 17](../joyrm/joy17.py) · [计分依据](../GRAPH16.md) | 独立计算终局胜利及两场 Boss 战的表现。不读图谱分数。 |
| 图谱 | [数据](graph.json) · [筛选映射](../g7_build.py) · [关系摘要](adapter.rs) | 按牌组、获取顺序、已有供给和缺口为每个抓牌候选提供特征。 |

图谱 v0.115.0 的 183 个节点在训练模拟器单人牌池中映射到 165 个来源和 161 个候选。第 3 层前的[双向消息](../g10_edges.py)分别汇总“已有牌需要候选”和“候选需要已有牌”两种联系。第 4 层前加十维关系摘要的门控投影。[打分层](../g12_model.py)对比有图、无图两次前向的差异。

[条件策略](../g15_model.py)把直接的图谱支持度和可学习的修正加到打分上。只要有一张牌命中，图谱就能在有映射的合法候选之间调整顺序。训练时保留这组牌的总概率，[贪心执行](guide15.rs)时保留最高分。未知牌与跳过不直接改分。没有配合证据时沿用原策略。训练用的直接加权系数按两个角色各自的 KL 限额校准，独立于下方网站的演示。

[采样](../g15_collect.py)时图谱增量为零。每个选中局面，所有合法选项都在四条策略随机流下试到终局。自然选择进入 PPO，干预分支只提供排序依据。每个训练步都测关图、只用直接项、只用学习项和反转有向消息。另用[独立菜单](../g16_probe.py)测试早期箭头、拿牌顺序与错误连线，再用[整局评测](../g16_eval.py)核对胜负、独立高光和实战转化。没有奖励遵从图谱或特定卡牌。

[图谱续打](../g16_collect.py)在四条流中的两条里，以 35% 的混合比例探索后续已映射的牌。[对齐组](../g16_matched.py)从自然采样到更新都使用 3.5 的直接权重，分叉数据不变。对照[初始裁剪](../results/graph16-conflict.json)、[反向开关](../results/graph16-reverse.json)和[四组复训](../results/graph16-factorial.json)，可以区分图谱对选牌的直接影响和学习到的修正。按需求组的[结构测试](../results/graph16-semantics.json)仅评估图谱特征的信息损失。

## 网站与离线查询

在 `spirejoy/knowledge` 目录使用 Node.js，无需额外依赖。每行输入一个 JSON 对象，输出一行 JSON。以下 logits 用于演示。

```sh
node verify.mjs
node score.mjs <<'EOF'
{"deck":["RUPTURE","BLOODLETTING"]}
{"deck":["CORROSIVE_WAVE"],"actions":[{"id":"ACROBATICS","logit":0},{"id":"BLADE_DANCE","logit":0},{"id":null,"logit":0}],"lambda":0.3,"temperature":1}
EOF
```

- `deck` 使用当前仍持有的牌，按入手先后排列，可包含重复牌。若传入全套起始牌，请明确传入玩家选择的 `focus`，它必须在牌组内。缺省时第一张为起点。只支持战士和猎人的同职业牌，当前版本不接受跨职业或无色牌作为上下文。
- `recommend` 用最强来源边、其他来源的有限加成和当前功能缺口给出 K。单向边仅表示构筑建议，不代表需要按此顺序打牌。图谱允许反向边。网站用逐层展开、合并同名节点和移除回边的方法生成局部 DAG。
- `actions` 只传入本次实际可选的合法卡牌动作和跳过。跳过用 `null` 表示。未匹配的动作和跳过均保留，图谱加分为零。适配器计算 `softmax((logit + lambda * K) / temperature)`。默认 `lambda=0`、`temperature=1`。分布是动作偏好，未校准为胜率。
- 图谱只使用决策发生前可知的信息。禁止把之后的掉落、战斗结果或终局评分传进来。实验使用 Rust 采样和 Python 独立重算，均校验图谱、牌序、合法动作及温度。
- 图谱中的 181 张职业牌和 2 张生成牌基于 v0.115.0。已有模拟器与牌池可能有版本差异，每次构建都检查映射。未知牌应保留原策略。配合依据含 22 份真人录像的场景线索，`clips` 为相关场景，`observed` 表示画面能辨认的牌。权重为手工设定，未经真人校准。
- 机制核对依据为本机反编译的逻辑路径 `MegaCrit.Sts2.Core.Models.CardPools/IroncladCardPool.cs` 和 `MegaCrit.Sts2.Core.Models.CardPools/SilentCardPool.cs`。节点的 `source` 从 `MegaCrit.Sts2.Core.Models.Cards/` 对应到具体类型。触发条件另参照 `MegaCrit.Sts2.Core.Models.Powers/RupturePower.cs` 与 `MegaCrit.Sts2.Core.Models.Powers/CorrosiveWavePower.cs` 等。

## 验证

在 spirejoy 目录构建实验模拟器后运行 `bash knowledge/check14.sh`。训练对照、逐步监测和同菜单反事实检查见[实验说明](../GRAPH14.md)。
