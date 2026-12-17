# SpireJoy Stride 本地实验包

三个目录各包含同一起点微调出来的一套策略。`binary` 只学通关，`joint` 学通关和终局构筑兑现，`stride` 在相同终局目标外训练构筑塔预测随后至多三战的变化。三份权重必须来自同一目录。这里提供模拟器推理权重，不能直接装入游戏。

## 离线看结果

- `transfer.html` 提供独立留出的抓牌分叉。可以搜索具体卡牌或遗物，切换补牌、回费、生成、消耗四种预测，对照模拟中的实际结果。模型选择和预测最高的选项可能不同。两个分叉重复采用相同开局，只改变后续策略的随机抽样。
- `review.html` 提供新的完整对局，可以按开局和角色对照四个策略。`choices.html` 固定局面和选项比较抓牌头。训练起点与原版不同。
- `STRIDE.md` 列出指标、限制和对照。高分胜是规则代理，真人爽感及可学习性未测。

## 运行一局

使用本仓库 `codex/firejoy-video-rules` 的匹配工作区和 v0.111.0 模拟器。参照仓库安装说明，从 `spirejoy` 目录运行。假设解压目录为 `runs/stride/unpacked`。

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python stride_views.py play Silent 96899000 --folder runs/stride/unpacked/stride
uv run --locked python stride_views.py play Ironclad 96899000 --folder runs/stride/unpacked/joint
```

完整事件请加 `--full`。`stride.json` 存放公开汇总与策略 SHA-256，各目录里的 `summary.json` 含训练校验信息。包中不含模拟器、第三方游戏资源、真人视频或训练用优化器。
