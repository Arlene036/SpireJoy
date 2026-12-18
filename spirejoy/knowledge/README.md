# Spire Toy RLHF · 三个组件

[构筑图谱](https://arlene036.github.io/spire-joy-graph/) · [网页源码](https://github.com/Arlene036/spire-joy-graph) · [JoyRM 16 评测基线](../JOY16.md)

[训练与实测](../GRAPH14.md) · [主实验](../results/graph14.json) · [固定题](../results/graph14-probe.json) · [全选项分叉](../results/graph14-first.json) · [8 倍压力测试](../results/graph14-dose.json)

## 训练与评测

两个角色共用模型。构筑塔决定拿哪张牌和是否跳过，战斗塔在战斗时出牌。训练每一步都核对图谱的梯度、首选变化、概率变化和反转边的影响。

| 组件 | 入口 | 职责 |
|---|---|---|
| 策略 | [联合训练](../g14_fit.py) · [模拟](../g14_run.py) | 更新构筑塔和战斗塔的最后一层与输出头。 |
| 奖励 | [JoyRM 16](../joyrm/joy16.py) · [规则](../JOYRM16.md) | 独立计算终局胜利及两场 Boss 战的表现。不读图谱分数。 |
| 图谱 | [数据](graph.json) · [筛选映射](../g7_build.py) · [关系摘要](adapter.rs) | 按牌组、获取顺序、已有供给和缺口为每个抓牌候选提供特征。 |

图谱 v0.115.0 的 183 个节点在训练模拟器单人牌池中映射到 165 个来源和 161 个候选。第 3 层前的[双向消息](../g10_edges.py)分别汇总“已有牌需要候选”和“候选需要已有牌”两种联系。第 4 层前加十维关系摘要的门控投影。[打分层](../g12_model.py)对比有图、无图两次前向的差异。

[条件策略](../g14_model.py)只在支持的牌之间调整相对顺序。训练时固定该组总概率，[贪心执行](split14.rs)时保留组内最高分。未知牌、跳过和其他未命中项的分数不变。摘要为空或只有一个有摘要的候选时，图谱不能直接改变首选。额外放大的系数作用于图谱引起的分差，独立于下方网站的标量演示。

[采样](../g14_collect.py)对每个入选局面的所有合法选项分叉两次。自然决策参与 PPO，强制分叉只作排序监督。[留出开局](../g14_first.py)另做首次分歧回放，逐项试完再回到同一策略。[生成牌审计](../g14_children.py)核对不同生成实例是否被打出和有效命中。所有图谱诊断与真人选牌均不作为奖励。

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
