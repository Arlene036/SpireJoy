# Spire Toy RLHF · 三个组件

[构筑图谱](https://arlene036.github.io/spire-joy-graph/) · [网页源码](https://github.com/Arlene036/spire-joy-graph) · [JoyRM 16 评测基线](../JOY16.md)

[训练与实测](../GRAPH5.md) · [汇总数据](../results/graph5.json) · [新开局复测](../results/graph5-replication.json)

训练器将有向构筑图谱接入抓牌采样和 PPO 概率重算。关图对照分开检查局面内的直接影响和网络参数的变化。游戏内助手保持原样。

| 组件 | 入口 | 作用 |
| --- | --- | --- |
| Policy | [g5_fit.py](../g5_fit.py) 与 [g5_run.py](../g5_run.py) | 战士与猎人共用双塔策略。根据完整的公开状态对合法候选评分。 |
| Reward | [joyrm/joy16.py](../joyrm/joy16.py) 和 [评分说明](../JOYRM16.md) | 根据战斗证据判断实际兑现的联动，提供终局奖励。 |
| Knowledge Graph | [graph.json](graph.json)、[已有牌缺口](prior.rs)、[候选需要](support.rs) | 根据当前牌组与已获得牌的先后顺序，提供可撤掉的双向支持分。 |

## 实验训练器

[编译器](../kg_build.py) 只读取节点、方向、功能分组和身份元数据。图谱里的单卡权重、网站额外规则、录像、热度、玩家决策均不进训练器。183 个节点按名称映射到模拟器，其中 165 个可提供上下文，161 个可获加分。仅匹配名字不保证跨版本效果相同。

[条件重排](rank.rs)保留局部拿牌概率或贪心决定。训练时第一幕权重 6，第二幕 4，第三幕 2。支持关图、单向、双向和错配对照。[关系记忆](memory.rs)可以从训练好的查询和键重建功能组。完整表重建和隐藏关系测试分别见[诊断数据](../results/graph5-memory.json)。单人修正版过滤了三个联机目标，保留 476 个非空需求组。下方 JS 接口服务于网站演示，计分方式与实验程序有差异。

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

在 spirejoy 目录构建实验模拟器后运行 `bash knowledge/check.sh`。训练对照、逐步监测和同菜单反事实检查见[实验说明](../GRAPH3.md)。
