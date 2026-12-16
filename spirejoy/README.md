# SpireJoy

**[V4 · 纯模拟训练、模型结构与配对结果](MODEL_V4.md)**　[英文网络结构图](V4_ARCHITECTURE.svg) · [单局运行](v4_play.py) · [盲评](v4_blind.py)

当前 V4 构筑策略从随机初始化开始，只使用模拟器数据。原版 Instinct 自博弈权重保持冻结。旧版 V2 Blend、V3 含真人决策，仅供历史对照。

[历史 V3 结构、训练目标与三策略对照](ARCHITECTURE_V3.md)

**Learning Human-Interpretable and Enjoyable Deck-Building Strategies through Multi-Objective Reinforcement Learning**

[V3 构筑与战斗实验](V3_RESULTS.md) · [Aggregate results](results/) · [V3 simulation entry point](v3_play.py)

## Original pilot

SpireJoy is an experimental card-reward policy for Ironclad and Silent. It keeps Spire Mentor’s Instinct network frozen. Instinct proposes two choices, including skip when it ranks high enough. A small adapter trained on game outcomes can replace the first choice with the second. The simulator still handles a whole run. No game mod or live play is involved.

**Status:** pilot. Enjoyment is a rule-based proxy. The adapter has interpretable features, but the original network still determines the shortlist. No human learning or preference claim is made.

[Training log](models/training.json) · [Upstream weights](../weights/README.md)

## Joint decision

```mermaid
flowchart LR
    state[Public game state] --> base[Frozen Instinct]
    base -->|All other actions| game[Simulator]
    base -->|Top two card choices| gate{Keep or swap}
    state --> bins[Deck concepts]
    bins --> head[Learned scoring function]
    offers[Card identities and role tags] --> head
    head --> gate
    gate --> game
    game --> ret[Win and highlight returns]
    ret -. REINFORCE .-> head
```

Let A be Instinct's favorite card action and B its runner-up. For the adapter score s, choose B when

```text
alpha * (s(B) - s(A)) > 1.5
```

Ties keep A. Other legal actions cannot enter the shortlist. In particular a never-shortlisted combo piece gets no exploration here. This design preserves the original policy on all combat, map, shop, removal and upgrade screens. A different deck can still change future decisions.

## Run locally

From the repository root, use Rust 1.99.1 and uv. The pilot ran on macOS ARM64, CPU only. This research tool is for players who own the game. See the upstream [license](../LICENSE) and [notice](../NOTICE).

```bash
rustup toolchain install 1.99.1 --profile minimal
uv run --no-project scripts/fetch_weights.py --net allchar
cd spirejoy
cp ../sts2-pycli/data/e2e/allchar_e2e_d11000_ema0999.e2ew net.e2ew
cargo +1.99.1 build --release --locked
uv sync --locked
uv run python -m pytest -q
# Evaluate the released adapters. Adjust JOBS to limit CPU use.
JOBS=6 uv run python study.py eval
uv run python report.py
uv run python explain.py
```

For a smaller comparison use `uv run python study.py eval teacher joint`. The full report expects all six conditions. The runner checks the Instinct SHA-256. The simulator defaults to v0.111.0. Leave STS2_E2E_GAME_VERSION unset.

### Retrain

In a separate clean checkout with the same setup, run the following commands inside spirejoy. Training replaces the local adapter checkpoints. Do not reuse cached runs across protocol changes.

```bash
JOBS=6 uv run python study.py train
JOBS=6 uv run python study.py eval
uv run python report.py
uv run python explain.py
```

- Warm start uses 32 seeds (30000–30031) per character, once greedy and once with occasional top-two exploration. The latter uniformly samples the top two at 25% of card rewards. This pilot reused those 128 simulator runs from an earlier study at the same upstream revision. The runner regenerates them on a fresh checkout.
- A regularized conditional logit model learns from each card choice. The relative per-action weights are 4 for a highlight win, 1 for another win and 0.35 for a loss. Normalize to mean one. Minimize weighted cross-entropy plus 1.5 times squared parameter norm with L-BFGS.
- The eight-concept adapter then gets two on-policy REINFORCE updates per character. Each batch has 12 fresh episodes (41000–41023). Sample B with probability sigmoid(s(B) − s(A) − 1.5). Use the undiscounted return **win + 0.75 × highlight win**, a leave-one-out batch baseline, global gradient norm clip 1 and learning rate 0.18. This is fixed scalarization of two objectives. It does not train a critic or fine-tune Instinct. Two steps test the training path and cannot establish convergence.
- Evaluation is greedy, single attempt per condition on 20 new seeds per character, sampled once with Python Random(1729). No test seed is used to fit the weights. The same seeds appear across all policies. No search or retry after losses. Simulator errors stop the experiment. Results can vary with numerical libraries.

## Questions and controls

| Mode | Test |
|---|---|
| teacher | Original Instinct |
| joint | Primary model, alpha 1 after online training |
| warm | Same decision rule, before online updates |
| strong | Same trained weights, alpha 2 at inference |
| cb4 / cb8 | Standalone warm-start models, all card options, no teacher logits at the reward screen |

**RQ1.** How much win rate is retained when deck state is compressed? Both standalone models see act, deck-size bin, card options and functional tags. CB4 adds low/medium/high bins for offense, defense, draw and exhaust. CB8 also adds discard, energy, expensive cards and powers. These are hand-coded concepts with imperfect keyword matches. Candidate IDs are still visible. See [policy.py](policy.py). The two controls measure information restriction, not actual human learning.

**RQ2.** Does giving the adapter more influence improve highlight wins per attempt without reducing win rate? Compare teacher, joint and strong. This is a three-point inference sweep, not an estimated Pareto frontier. Compare warm and joint separately to isolate the two online updates. Combat operator skill is held fixed throughout.

## What counts as a highlight win?

A victory with any one event against an Act 2 or 3 boss, deduplicated per run.

- Burst: at least 210 net enemy HP loss between the first and last decision in one turn, or 125 across adjacent decisions in that turn.
- Fast finish: last observed decision by turn three.
- Ironclad exhaust: a listed exhaust-related enabler has been played in that fight, then by turn four a turn has at least eight exhausted cards at its final snapshot, seven plays and 45 net HP loss.
- Long chain: fourteen plays in one turn, or eleven with an eligible card name repeated three times. Shivs, Anger and basic strikes/defends are excluded from the repeat check.

Snapshots are taken before actions. They may miss lethal hits, include temporary cards or count enemy departures. A repeated name does not establish an infinite loop. These proxies may favor Ironclad and should not be used to rank characters. Inspect [metrics.py](metrics.py) for exact definitions. Report both highlight wins per win and per attempt, since the former can rise just by losing more games.

SpireJoy builds on [tfriedel/spire-mentor](https://github.com/tfriedel/spire-mentor/tree/afe80c52af115e71fb256d9357bad2a326ea2c2d). This independent fork has no affiliation with Mega Crit.

### Inspect a recommendation

The locally generated `overrides.csv` lists every joint decision that changed Instinct’s first choice. It includes the observed deck bins, the alternative, and the exact contribution of each adapter feature to the margin. Positive terms support switching and negative terms support keeping the original action. The fixed original-choice bonus subtracts 1.5 from each margin. This explains the scoring rule. Effects on outcomes require a separate intervention.
