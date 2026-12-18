# Spire Toy RLHF · 三个组件

[构筑图谱](https://arlene036.github.io/spire-joy-graph/) · [网页源码](https://github.com/Arlene036/spire-joy-graph) · [JoyRM 16 评测基线](../JOY16.md)

[训练与实测](../GRAPH3.md) · [汇总数据](../results/graph3.json)

实验训练器将有向构筑图谱接入抓牌采样和 PPO 概率重算。每次更新都检查撤掉图谱后的选牌。游戏内助手保持原样。

| 组件 | 入口 | 作用 |
| --- | --- | --- |
| Policy | [kg_fit.py](../kg_fit.py) 与 [kg_scale.py](../kg_scale.py) | 策略生成对局动作，对合法候选给出偏好。实验检查点仍按项目约定保存在本地。 |
| Reward | [joyrm/joy16.py](../joyrm/joy16.py) 和 [评分说明](../JOYRM16.md) | 对完整轨迹评估实际兑现的联动，提供终局奖励。 |
| Knowledge Graph | [graph.json](graph.json) 和 [query.mjs](query.mjs) | 根据当前已知抓牌历史和构筑起点，为同职业候选提供方向性加分。 |

## 实验训练器

[编译器](../kg_build.py) 只读取节点、方向、功能分组和身份元数据。图谱里的单卡权重、网站额外规则、录像、热度、玩家决策均不进训练器。183 个节点按名称映射到模拟器，其中 165 个可提供上下文，161 个可获加分。仅匹配名字不保证跨版本效果相同。

[构筑先验](prior.rs) 读取决策前仍持有的不同组件，按观察到的入手顺序区分最早、最近和其他来源。每组已有同功能牌越多，对应的支持越弱。默认关闭。权重 1 和 2 直接改变抓牌 logits。权重 3 使用[条件分布](rank.rs)，先保留是否拿牌的概率，再调节卡牌排名。只有策略能做决定。终局评分器看不到图谱分。下方的 JS 例子用于网站的离线演示，两套算法共用图谱数据，打分细节不同。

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
