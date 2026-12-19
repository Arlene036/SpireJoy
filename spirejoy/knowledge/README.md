# Spire Toy RLHF · 三个组件

[构筑图谱](https://arlene036.github.io/spire-joy-graph/) · [网页源码](https://github.com/Arlene036/spire-joy-graph) · [JoyRM 16 评测基线](../JOY16.md)

[训练与实测](../GRAPH17.md) · [主结果](../results/graph17.json) · [固定题](../results/graph17-probe.json) · [标签复验](../results/graph17-reliability.json) · [图谱权重](../results/graph17-dose.json)

## 训练与评测

两个角色共用模型。构筑塔决定拿哪张牌和是否跳过，战斗塔在战斗时出牌。每步记录固定菜单的开关图谱差异与上下文响应，训练结束后再测试错配关系和反转方向。

| 组件 | 入口 | 职责 |
|---|---|---|
| 策略 | [联合训练](../g17_fit.py) · [模拟](../g17_run.py) | 更新构筑塔和战斗塔的最后一层与输出头。 |
| 奖励 | [JoyRM 17](../joyrm/joy17.py) · [计分依据](../GRAPH17.md) | 独立计算终局胜利及两场 Boss 战的表现。不读图谱分数。 |
| 图谱 | [数据](graph.json) · [筛选映射](../g7_build.py) · [关系摘要](adapter.rs) | 按牌组、获取顺序、已有供给和缺口为每个抓牌候选提供特征。 |

图谱 v0.115.0 的 183 个节点在训练模拟器单人牌池中映射到 165 个来源和 161 个候选。第 3 层前的[双向消息](../g10_edges.py)分别汇总“已有牌需要候选”和“候选需要已有牌”两种联系。第 4 层前加十维关系摘要的门控投影。[打分层](../g12_model.py)对比有图、无图两次前向的差异。

[条件策略](../g15_model.py)把直接的图谱支持度和可学习的修正加到打分上。只要有一张牌命中，图谱就能在有映射的合法候选之间调整顺序。训练时保留这组牌的总概率，[贪心执行](guide15.rs)时保留最高分。未知牌与跳过不直接改分。没有配合证据时沿用原策略。训练用的直接加权系数按两个角色各自的 KL 限额校准，独立于下方网站的演示。

[采样](../g17_collect.py)和更新都使用 3.5 的图谱系数。每个选中菜单用两个策略随机流分别尝试全部合法动作，包含跳过。受控动作给出比较依据。之后由策略自主选择的构筑和战斗动作可以进入 PPO。[首次可打对照](../g17_contact.py)额外保留首次能打出该牌型的决策，无论实际选择什么。人类的选牌、图谱一致性、牌组大小和剩余生命都不提供奖励。

[固定菜单](../g17_probe.py)量化直接排序与学习调整的差别。[整局对照](../g17_eval.py)测量胜负、独立高光与实战资源传递。[初始损失导数](../results/graph17-pressure.json)和[分叉标签重复性](../results/graph17-reliability.json)检查训练信号是否互相抵消。需求组的具体用途没有单独传给关系投影，部分不同需求会产生相同的十维摘要。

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

在 spirejoy 目录构建实验模拟器后运行 `bash knowledge/check17.sh`。训练对照、逐步监测和同菜单反事实检查见[实验说明](../GRAPH17.md)。
