# Spire Toy RLHF · 三个组件

[构筑图谱](https://arlene036.github.io/spire-joy-graph/) · [网页源码](https://github.com/Arlene036/spire-joy-graph) · [JoyRM 16 评测基线](../JOY16.md)

[训练与实测](../GRAPH6.md) · [配对评测](../results/graph6.json) · [局面敏感性](../results/graph6-probe.json) · [追加训练](../results/graph6-extra.json)

图谱参与策略的抓牌采样、PPO 概率重算和分叉排序。训练中保留随机关图复算所需的原始得分。独立终局评分器读取战斗记录，结算前去掉图谱日志。实验不改变游戏内助手。

| 组件 | 入口 | 职责 |
|---|---|---|
| Policy | [联合训练](../g6_fit.py) · [模拟采样](../g6_run.py) | 两角色共用双塔。抓牌时用关系头调整卡牌相对得分。 |
| Reward | [JoyRM 16](../joyrm/joy16.py) · [规则](../JOYRM16.md) | 依据真实战斗证据计算终局回报。 |
| Knowledge Graph | [图谱](graph.json) · [关系头](relation.rs) | 结合已有牌的缺口与候选需要的供给。 |

## 训练与部署接口

[编译器](../g6_build.py) 按唯一名称匹配 183 个节点，其中 165 个可提供上下文，161 个可评分。单人模式过滤三个联机目标。跨版本同名牌的效果可能不同。网站标量推荐、视频与玩家选择均不进入训练。两个方向共 16 个可学习参数。[条件重排](rank.rs)保留局部跳过概率或贪心跳过决定。基础倍率按幕依次为 6、4、2，实验比较关图和 1 至 3 倍。下方 JS 接口用于网站演示，与训练时的关系头分开。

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
