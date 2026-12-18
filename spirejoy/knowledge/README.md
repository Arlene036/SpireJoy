# Spire Toy RLHF · 三个组件

[构筑图谱](https://arlene036.github.io/spire-joy-graph/) · [网页源码](https://github.com/Arlene036/spire-joy-graph) · [JoyRM 16 评测基线](../JOY16.md)

[训练与实测](../GRAPH11.md) · [配对评测](../results/graph11.json) · [图谱隔离测试](../results/graph11-probe.json) · [单次选择分叉](../results/graph11-first.json)

两个角色共用策略网络。图谱只参与抓牌决策。战斗结果和图谱输入沿不同路径处理，独立评分器不读取图谱查询或推荐分。

| 组件 | 入口 | 职责 |
|---|---|---|
| Policy | [训练](../g11_fit.py) · [模拟](../g11_run.py) | 构筑和战斗联合更新。在第三层前传递相连牌的信息，第四层前再加关系摘要。 |
| Reward | [JoyRM 16](../joyrm/joy16.py) · [规则](../JOYRM16.md) | 用最后两场 Boss 战的证据计算胜局回报。 |
| Knowledge Graph | [图谱](graph.json) · [编码](adapter.rs) | 根据持有顺序、已有来源的缺口和候选需求构造十维向量。 |

## 训练与部署接口

[离线编译](../g7_build.py) 使用旧模拟器的单人映射。183 个节点中有 165 个上下文来源和 161 个可评分候选，三个联机目标已移除。未知候选自身的增量为零。其他已知候选仍可能通过注意力影响它的相对得分。无匹配关系或零倍率时使用原策略。投影矩阵有 2,560 个参数，按候选共享。[自适应倍率](gate8.rs) 另有 20 个共享参数，读取候选向量以及它与菜单均值的差。父策略在 4 倍下采样。PPO 重算保留抓牌时的 16% 均匀探索，分叉排序使用混合前的温度缩放分数。

[第三层前的连接](../g10_edges.py)把当前可见牌组的隐藏向量按两个方向分开平均，读取的是与候选相连的具体牌。两端都要在单人候选映射中。消息有 1,024 个跨角色共享的参数，零初始化。早期增量系数为 32。方向拆分组将相连 token 的两个方向分别求均值，对均值之和与均值之差使用独立参数，系数分别为 16 和 48。训练后可以单独关闭早期增量并保留关系摘要。两条路径都关闭时模型保留已学到的参数。方向对照固定两项均值，只改变两项之差。[Rust 消息计算](message10.rs)和[边查询](links10.rs)在独立的模拟器里运行。下方 JS 是网站演示用的查询接口，其标量分数不进入训练。

每个开局抽四个抓牌菜单，所有合法选项在两条随机流上完成续打。扩充组另选每局一个菜单，再为全部选项各加两次续打。结果用于动作排序，PPO 只使用自然采样。详情见[样本对齐](../g9_data.py)、[同菜单干预](../g11_probe.py)、[额外分叉](../g11_extra.py)和[战斗证据核查](../g11_use.py)。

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

在 spirejoy 目录构建实验模拟器后运行 `bash knowledge/check10.sh`。训练对照、逐步监测和同菜单反事实检查见[实验说明](../GRAPH11.md)。
