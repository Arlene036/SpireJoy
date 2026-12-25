# SpireJoy · Graph 21

SpireJoy tests whether a directed knowledge graph and a terminal reward for combat synergies can teach a shared Ironclad and Silent policy to build more coherent decks at A10. The graph can change which card the policy takes. The harder question is whether the ensuing deck puts that interaction to use.

The Joy policy produced **404 rule-defined highlights in 1,444 wins (28.0%)** over 2,000 held-out starts. Win-only training produced 379 in 1,413 wins (26.8%). The target is more than 70% of wins. No human enjoyment ratings were collected for these runs.

[Experiment report](spirejoy/GRAPH21.md) · [Gradient analysis](spirejoy/GRAPH21_SIGNAL.md) · [Policy training](spirejoy/g21_fit.py) · [Directed graph](spirejoy/knowledge/README.md) · [Terminal reward](spirejoy/joyrm/joy17.py) · [Paired results](spirejoy/results/graph21.json)

## Model

```text
BUILD INPUT • visible tokens at the reward menu
[run / hero, act, floor, A10, HP, gold] [boss] [map] [relic A] [potion B]
[deck A × 2] [deck B+] [deck C] ... [offer A] [offer B+] [offer C] [skip]

COMBAT INPUT • visible tokens at a play decision
[run] [player] [enemy A] [power] [hand A] [hand B+] [pile C] ...
[play A → enemy A] [play B] [end turn]

  IDs + section + category embeddings + MLP(numerical fields, static features)
                    [x₀] [x₁] ... [xₙ]   width 256
                                    │
           ┌── Frozen shared Transformer blocks 1 and 2 ───┐
           │ U = RMSNorm(X)                                │
           │ Q = U Wq    K = U Wk    V = U Wv              │
           │ Y = X + SelfAttention(Q,K,V)    4 heads × 64  │
           │ X′ = Y + SwiGLU(RMSNorm(Y))    256 → 704 → 256│
           └─────────────┬────────────────────────────┬────┘
                         │                            │
    DRAFT ONLY           │                            │
    [held B+] → [offer A]│   forward mean             │
    [offer A] → [held C] │   reverse mean             │
    separate weights   → +  gain × messages           │
            [A′] [B′] [C′] [skip]                     │
                         │                            │
             Frozen block 3 • same weights on both paths
                         │                            │
              BUILD TOWER                       COMBAT TOWER
    [gap] [supply] [order] ...                        │
      10 fields per offer                             │
    linear + learned gate → +                         │
            [A″] [B″] [C″] [skip]                     │
                         │                            │
               Block 4B + RMSNorm           Block 4C + RMSNorm
               Q ← state, options           Q ← state, actions
               K,V ← visible tokens         K,V ← visible tokens
               SiLU(option + kind + state) on each tower
                 ┌───────┴────────┐                   │
             Draft 256→1    Other build 256→1   Combat 256→1
                 │
    [routed score]  [same tower with both graph inputs off]
          └─────┬─────────────┘
     [10 graph fields] [10 centered fields] [deficit] [graph shift]
                │     22 → 2 shared linear weights + tanh
                ├── adjust the graph shift
                └── adjust a fraction of the deficit
                             │
    [unmet need] [order] [supply] [coverage] → support per card
  [raw A] [raw B] [raw C] [raw skip]  ← base tower
       │       │       │       │
  [ + ΔA ] [ + ΔB ] [ + ΔC ]   │      ← λ × support + bounded learned shift
       └───────┬───────┘       │
   keep mapped card mass       │      ← fixed sum in training
   keep mapped card max        │      ← fixed max in greedy play
       │       │       │       │
      [A]     [B]     [C]    [skip]   → pick one legal action

  INITIALIZATION  • scale only the draft output weights by 0.30
  FIXED           • graph messages, gate, projection, mixer and prior
  TRAINABLE       • Block 4B, Block 4C and their policy heads

  Frozen JoyRM 17 • final boss combat logs and outcome → one payout
  Joint update    • clipped PPO + KL + reliability-weighted ranking
  After Adam      • project draft score scale → check KL → accept or backtrack
```

The policy shares three frozen Transformer blocks across both heroes and uses separate trainable final blocks for combat and build decisions. Each draft candidate receives messages from cards already held. A directed graph supplies ten features per offer, including demand, supply and acquisition order. The graph maps 165 sources and 161 targets from v0.115.0 into the v0.111.0 simulator. Relics remain ordinary policy tokens. Unmapped options retain their base scores.

The initial draft output weights are scaled by 0.30. The fixed prior has coefficient 3.5. It preserves the probability mass of mapped cards during sampling and their highest score during greedy rollout. This preserves the immediate take or skip boundary. PPO can still change that boundary by updating the base policy.

## Reward and learning

The independent rule model reads final boss event logs and the run outcome. It attributes effective output, resource use, reuse and realized interactions. The style bonus uses the strongest of six signals for strength, burst, exhaust cycles, discard cycles, poison and shivs.

~~~text
P = 0.30 output + 0.25 engine + 0.25 synergy + 0.20 realization
J = min(1, 0.50 P + 0.25 conversion + 0.25 reuse + 0.15 max(style))
R = win × (0.10 + 0.90 J²)
L = 0.55 draft + 0.20 other_build + 0.25 combat
  + 0.20 rank_with_graph + 0.20 rank_without_graph
~~~

Each action loss combines clipped PPO and an old-to-new KL penalty. The ranking terms compare changes in score gaps using weighted returns from paired continuations. Both treatments share initial weights, graph settings, opening seeds and budget. Win-only training replaces R with the binary win indicator. Neither treatment rewards compliance with the graph, specific card choices, skipping, remaining health or deck size. Human play and community pick rates stay outside training.

Each of two stages uses 64 openings per hero and four optimizer steps. Both policies share the first batch and resample from their own checkpoints for the second. Every selected draft state branches over all legal choices, including skip when available. Two matched random streams continue each action to the end. Forced actions enter the ranking comparison only. Draft sampling uses temperature 1.5 and 16% uniform exploration. Evaluation uses greedy decisions.

## Paired evaluation

| Hero | Policy | Win rate | Highlights/win | Highlights/start | Mean winning deck size |
|---|---|---:|---:|---:|---:|
| Ironclad | Starting policy | 75.0% (750/1000) | 30.4% (228/750) | 22.8% (228/1000) | 34.30 |
| Ironclad | Win only | 78.6% (786/1000) | 28.5% (224/786) | 22.4% (224/1000) | 33.54 |
| Ironclad | Joy | 80.3% (803/1000) | 30.8% (247/803) | 24.7% (247/1000) | 33.66 |
| Silent | Starting policy | 64.7% (647/1000) | 24.3% (157/647) | 15.7% (157/1000) | 36.55 |
| Silent | Win only | 62.7% (627/1000) | 24.7% (155/627) | 15.5% (155/1000) | 36.55 |
| Silent | Joy | 64.1% (641/1000) | 24.5% (157/641) | 15.7% (157/1000) | 36.58 |

The Joy minus win-only differences in percentage points were **+1.55 [+0.20, +2.85] for wins per start**, **+1.16 [-0.89, +3.15] for highlights per win** and **+1.25 [-0.25, +2.75] for highlights per start**. Brackets give 95% intervals from 5,000 paired bootstrap draws over openings. Each treatment has a single training run. The [Pulse metric](spirejoy/pulse_reward.py) requires a win and a fixed hero-specific threshold calibrated on historical victories. It shares some combat evidence with Joy.

A [post-hoc breakdown](spirejoy/results/graph21-paired-wins.json) found 1,331 openings where both policies won. On 104 of those openings, the win-only policy had an ordinary win and the Joy policy cleared the highlight threshold. The reverse happened on 78. One-sided wins contributed a net loss of one highlight. Ironclad accounted for 23 of the 25 additional highlights overall.

The overall win-rate interval lies above zero. Both highlight intervals include zero. The historical win-only checkpoint reached 402 highlights and 1,459 wins on the same 2,000 starts. None of the evaluated configurations hit the simulation limit.

## What changes a draft choice?

At [941 fixed menus](spirejoy/results/graph21-probe.json), removing the graph changed 156 choices. Doubling its direct coefficient from 3.5 to 7 changed 93. Reversing acquisition order changed none. Swapping the training reward changed only six. These observations measure local sensitivity. They do not establish that a decision improved the run.

In 356 fully mapped menus with conflicting base and graph preferences, the learned correction enabled 47 additional switches and cancelled three. The [offer audit](spirejoy/g21_offer_gap.py) checks for each candidate whether any increase in the direct coefficient could close the gap while holding the menu and learned scores fixed.

The [paired continuation study](spirejoy/results/graph21-forks.json) follows every option from 128 additional draft states with two streams and four tower combinations. The [combat audit](spirejoy/results/graph21-observe.json) separately tracks paid effects, damage blocked and repeated hits after a redraw. Direct transfer accounting misses some indirect chains and passive effects.

## Offline use

The local macOS package includes a simulator, eight policy configurations, the scorer, aggregate results and a browser for the fixed menus. From the extracted folder, run

~~~sh
uv run --no-project python play.py Silent 111303000 --policy guide
uv run --no-project python play.py Silent 111303000 --policy win
uv run --no-project python play.py Silent 111303000 --policy off
~~~

Use `guide` for Joy, `win` for the paired win-only policy and `off` for the Joy weights with graph inputs disabled at inference. Git tracks source and aggregates. Training and replay require the local parent checkpoints, simulation records, compatible engine and pinned reward archive. The in-game assistant remains unchanged.
