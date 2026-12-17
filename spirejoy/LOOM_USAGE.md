# SpireJoy Loom 本地实验包

`loom` 用通关与终局构筑表现训练，`binary` 只用通关训练。解压后，选择一个目录并同时使用里面的抓牌、其他构筑和战斗三份权重。它们适用于配套研究模拟器，游戏本体无法直接加载。

## 离线看对局

打开 `review.html`，默认左侧是 Loom，右侧是纯胜负组。可以切换原版 Instinct。每一行对照同一角色和同一开局。分岔后的地图、牌与遗物机会可能不同。

- 选「左侧连续增伤」、「左侧同牌等额」或「左侧重抽再打」查看有对应战斗片段的胜局。片段合并每次手动出牌的实际敌方损血。下方首领战记录可以核对这个回合还做了什么。
- 选「左侧跨战配合」可以看双首领之前三战中至少有一战出现过、且两场末幕首领战都能看到的同一对配合。「左侧后期出现」还要求这对配合在本局最初三战中没有记录。展开配合就能查看具体牌名。
- 选「两边都赢」观察两种构筑都能通关的开局。展开逐层选牌，对照候选和跳过。
- 打开 `choices.html` 固定同一决策状态、牌组、遗物与候选，看首选是否改变。训练起点和原版是不同的策略。无需提交任何选择或反馈。

`LOOM.md` 说明训练、评测与限制。`LOOM_VIDEO.md` 列出录像与观察依据。高分胜按配套规则计算，没有真人评分含义。

## 运行一局

使用仓库 `codex/firejoy-video-rules` 的匹配工作区和 v0.111.0 模拟器。参照仓库安装说明从 `spirejoy` 目录运行，假设解压目录为 `runs/loom/unpacked`。

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python loom_views.py play Silent 97030000 --folder runs/loom/unpacked/loom
uv run --locked python loom_views.py play Ironclad 97030000 --folder runs/loom/unpacked/binary
```

完整事件请加 `--full`。`loom.json` 存放汇总与策略 SHA-256。每个模型目录内的 `summary.json` 含依赖和训练校验信息。运行器会核对权重与本地模拟器的摘要。包中不含模拟器、游戏资源、真人视频或训练用优化器。
