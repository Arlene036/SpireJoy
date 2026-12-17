# SpireJoy · Rules for scoring winning builds

This branch tests a deterministic reward for solo A10 Ironclad and Silent. The rules draw on [first-person accounts of play](https://github.com/Arlene036/SpireJoy/blob/6f287a5/spirejoy/preferences/INDEX.md). They use no fitted preference weights. The experiment scores existing simulation logs offline. The PPO trainer and policy checkpoints remain unchanged.

[Design and results in Chinese](spirejoy/VIDEO_RULES.md) · [Scoring](spirejoy/video_rules.py) · [Replay analysis](spirejoy/video_rules_audit.py) · [Results](spirejoy/results/video-rules.json) · [Tests](spirejoy/test_video_rules.py)

## Reward

Each Act III boss produces three scores from the complete event stream. Burst measures the strongest turn and largest hit within it. Chain measures effective damage reached through resource transfers between distinct card instances. Recurrence measures how much damage one instance supports when redrawn and used again within two turns. Overkill, player HP, specific card names, deck size, skips, raw action counts and community frequencies earn no bonus.

For each dimension, combine 65% of the stronger fight and 35% of the weaker fight. The default score preserves the strongest dimension and gives diminishing credit to the others. With a cycling preference fixed before play, average the default score and recurrence. The weights are design choices. These scores have no calibration to a human enjoyment probability.

```text
[Act III boss 1]   [Act III boss 2]    full ordered combat events
        │                  │
        └── realized hits, transfers, fresh draws, instance reuse
                           │
            [Burst]    [Chain]    [Recurrence]
                           │
         S = 0.65 max(x) + 0.35 (1 − product(1 − x))
                           │
              W = win       J = W × S
              R = 0.2 W + 0.8 J
```

## Replay checks

Among 180 menus with 2,900 continuations, 570 pairs of alternatives won all four repeats on both sides. Three repeats predicted the direction of the fourth as follows. Ties receive half credit. Intervals resample parent starts. The comparisons measure repeatability within the simulator only.

| Character | Pairs | V9 control | Default rules | Cycling focus | Default minus V9, 95% interval |
|---|---:|---:|---:|---:|---:|
| Ironclad | 369 | 52.0% | 52.8% | 49.2% | −4.5 to +6.2 pp |
| Silent | 201 | 51.4% | 57.1% | 51.9% | −0.3 to +11.8 pp |

Neither comparison establishes an improvement. On the calibration panel, only 60.7% of enemy HP loss in Silent wins could be traced to specific plays, versus 91.1% for Ironclad. Delayed effects, relic synergies and defensive setups can be missed. Human preference and the effect on a newly trained policy remain unmeasured.

## Reproduction

Use local [V9 event logs](spirejoy/README.md) with the calibration, parent, update-four and first four training splits. The published results include only aggregates and input identifiers.

```sh
cd spirejoy
uv run --locked python -m pytest -q test_video_rules.py
uv run --locked python video_rules_audit.py --root runs/v9
```

## Policy used for the replay study

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9-3 ·  Public-state Transformer

 BUILD    [Run] [Boss] [Deck A ×2] [Deck B+] [Relic] [Potion] [Map] ...
          [Offer A] [Offer B] [Offer C] [Skip]

 COMBAT   [Run] [Player] [Enemy 1] [Hand A] [Hand B] [Pile C] [Power] ...
          [Play A → Enemy 1] [Play B] [End turn]

                One token at a time, same embedding weights
        ┌─────────────────────────┐     ┌──────────────────────────────┐
        │ ID, category, section   │     │ 210 numeric + 48 prior slots │
        │ embedding lookup        │     │ symlog → 512 → SiLU → 256    │
        └───────────────┬─────────┘     └───────────┬──────────────────┘
                        └──────────── add ──────────┘
                                       │
                              [x₀] [x₁] ... [xₙ]
                               256 values each
                                       │
             ┌──── Shared Transformer block, repeated 3 times ────┐
             │  U = RMSNorm(X)                                   │
             │  Q = U Wq          K = U Wk          V = U Wv     │
             │  Y = X + SelfAttention(Q,K,V)       4 heads × 64  │
             │  Z = Y + SwiGLU(RMSNorm(Y))       256 → 704 → 256 │
             └─────────────────────────┬─────────────────────────┘
                                       │
                           Route by decision type
                   ┌───────────────────┴──────────────────┐
             BUILD TOWER                            COMBAT TOWER
          Block 4B → RMSNorm                     Block 4C → RMSNorm
              │        │                             │        │
          [options] [state]                      [options] [state]
              │        ├──────────┐                  │        ├──────────┐
         Policy B ◄────┤          │             Policy C ◄────┤          │
              │     V_W(B)     V_J(B)            │     V_W(C)     V_J(C)
           π_build      │          │              π_combat     │          │
         PPO + fork     └── MSE ───┘                PPO        └── MSE ───┘
           entropy                                 entropy
```

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected score times win. Only the policy heads are needed at inference.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
