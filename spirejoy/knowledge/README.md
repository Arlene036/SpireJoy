# Spire Toy RLHF · 三个组件

[构筑图谱](https://arlene036.github.io/spire-joy-graph/) · [网页源码](https://github.com/Arlene036/spire-joy-graph) · [JoyRM 16 评测基线](../JOY16.md)

[训练与实测](../GRAPH12.md) · [配对评测](../results/graph12.json) · [图谱隔离测试](../results/graph12-probe.json) · [单次选择分叉](../results/graph12-first.json)

两个角色共用策略网络。图谱只参与抓牌决策。战斗结果和图谱输入沿不同路径处理，独立评分器不读取图谱查询或推荐分。

| 组件 | 入口 | 职责 |
|---|---|---|
| Policy | [训练](../g12_fit.py) · [模拟](../g12_run.py) | 构筑和战斗联合更新。在第三层前传递相连牌的信息，第四层前再加关系摘要。 |
| Reward | [JoyRM 16](../joyrm/joy16.py) · [规则](../JOYRM16.md) | 用最后两场 Boss 战的证据计算胜局回报。 |
| Knowledge Graph | [图谱](graph.json) · [编码](adapter.rs) | 根据持有顺序、已有来源的缺口和候选需求构造十维向量。 |

## 训练与部署接口

[离线编译](../g7_build.py) 使用旧模拟器的单人映射。183 个节点中有 165 个上下文来源和 161 个可评分候选，三个联机目标已移除。未知候选自身的增量为零。其他已知候选仍可能通过注意力影响它的相对得分。无匹配关系或零倍率时使用原策略。投影矩阵有 2,560 个参数，按候选共享。[自适应倍率](gate8.rs) 另有 20 个共享参数，读取候选向量以及它与菜单均值的差。父策略在 4 倍下采样。PPO 重算保留抓牌时的 16% 均匀探索，分叉排序使用混合前的温度缩放分数。

[第三层前的连接](../g10_edges.py)把当前可见牌组的隐藏向量按两个方向分开平均，读取的是与候选相连的具体牌。两端都要在单人候选映射中。消息有 1,024 个跨角色共享的参数，零初始化。主实验的早期增量系数为 32，[补充训练](../g12_boost.py)从起点就设为 64。两路输入可以在评测时一并关闭，保留其他权重与原始牌组。反转实验只交换早期两个方向的参数。[Rust 消息计算](message10.rs)和[边查询](links10.rs)在独立的模拟器里运行。下方 JS 的标量分数只用于网站演示。

[调分器](../g12_model.py)将有图与无图的抓牌分数放在同一口径下比较。它读取十维摘要、与菜单均值的十维差距、相对首选的差距及图谱引起的分数变化。44 个共享参数可以放大或缩小图谱的影响，也可以补足或扩大分差。初始增量为零。摘要为空的选项不直接调分。训练先调分再计算温度和探索概率。[离线执行器](mixer12.rs)使用相同计算。战斗与其他构筑动作不经过调分器。

每个开局抽四个抓牌菜单，所有合法选项至少续打两次。增样组每局再选两个菜单，将每个选项补到四次。完整组一半排序损失来自关图路径，PPO 使用自然采样。详见[样本对齐](../g9_data.py)、[额外分叉](../g12_collect.py)、[固定菜单](../g12_probe.py)、[留出续局](../g12_support.py)、[首次改选](../g12_first.py)与[战斗证据](../g12_use.py)。[双倍实验](../g12_weight.py)单独检查推理加权的影响。[加权后关图](../g12_remove.py)则复用训练增益为 64 的权重。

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

在 spirejoy 目录构建实验模拟器后运行 `bash knowledge/check10.sh`。训练对照、逐步监测和同菜单反事实检查见[实验说明](../GRAPH12.md)。
