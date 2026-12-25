# SpireJoy · Graph 22

SpireJoy tests whether a policy can learn to build and play synergistic decks in *Slay the Spire 2*. A directed knowledge graph informs drafting. A separate deterministic reward model scores combat outcomes at the end of each simulated run.

**The rank-weighted policy produced 391 rule-defined highlights in 1,443 wins across 2,000 A10 starts.** Its highlight rate among wins was 27.1%, short of the 70% target. The gain over win-only training was 1.50 percentage points per start, with a paired 95% interval of −0.05 to +3.05 points. These are simulation results. No human ratings were collected for this evaluation.

[Report](spirejoy/GRAPH22.md) · [Methods and diagnostics](spirejoy/GRAPH22_METHOD.md) · [Policy training](spirejoy/g22_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Reward model](spirejoy/joyrm/joy17.py) · [Evaluation data](spirejoy/results/graph22.json)

## Policy architecture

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

  INITIALIZATION  • identical frozen snapshot with draft head scaled by 0.30
  FIXED           • graph messages, gate, projection, mixer and prior
  TRAINABLE       • Block 4B, Block 4C and their policy heads

  Frozen JoyRM 17 • last two boss logs + outcome → J
  Training arms   • win W  |  standard W(.10+.90J²)  |  rank W(.02+.98F⁴)
  Joint update    • clipped PPO + KL + reliability-weighted ranking
  After Adam      • project draft score scale → check KL → accept or backtrack
```

Both heroes use the same policy parameters. The two towers share three frozen Transformer blocks. Each tower trains a separate final block and its own action heads. The graph injects directed messages after the second block and ten features per candidate after the third. Its parameters stay frozen in all three training arms. The graph maps 165 sources and 161 targets from v0.115.0 into the v0.111.0 simulator. Relics remain ordinary policy tokens.

The direct graph coefficient is 3.5. The adjustment preserves the total probability of mapped cards during sampling and the maximum score of those cards during greedy evaluation. It can reorder mapped cards. The base policy determines whether to take a card or skip. Training can change that boundary.

## Terminal reward and training

The scorer sees the outcome and the last two boss logs, with policy, branch and graph metadata removed. Its style bonus uses the highest of strength, burst, exhaust cycles, discard cycles, poison and shivs. Losing runs receive zero. No reward is attached to a card identity, agreement with the graph, deck size, skipping, or remaining health. Human decisions and community pick rates are excluded from fitting.

~~~text
P = 0.30 output + 0.25 engine + 0.25 synergy + 0.20 realization
J = min(1, 0.50 P + 0.25 conversion + 0.25 reuse + 0.15 max(style))
win       = W
standard  = W × (0.10 + 0.90 J²)
guide     = W × (0.02 + 0.98 F_hero(standard)⁴)

L = 0.55 draft + 0.20 other_build + 0.25 combat
  + 0.20 rank_with_graph + 0.20 rank_without_graph
~~~

The [calibration](spirejoy/g22_reward.py) gives each win its percentile among wins on disjoint simulated training openings for that hero. Ties receive half credit. Each action loss combines clipped PPO with a KL penalty. Each ranking loss compares score changes using paired return gaps weighted by their consistency across continuations.

All arms start from the same checkpoint, use the same samples and take eight Adam steps. For each of 64 seeds per hero, one draft menu prioritizes high graph support paired with low sampling probability, and one is drawn from the remaining menus. Every legal action at these 256 menus receives eight stochastic continuations. Forced actions are excluded from PPO. The 1,043 greedy continuations are reserved for diagnosis. [Sample audit](spirejoy/results/graph22-samples.json)

## Independent openings

All three main arms use the graph. The win-only arm changes the training reward from the shared starting point. Pulse supplies a fixed highlight criterion for evaluation. It shares some combat signals with the reward model.

| Hero | Objective | Win rate | Highlights/win | Highlights/start | Mean cards on wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Ironclad | Win only | 76.0% (760/1,000) | 28.8% (219/760) | 21.9% | 33.93 |
| Ironclad | JoyRM | 77.2% (772/1,000) | 30.6% (236/772) | 23.6% | 33.88 |
| Ironclad | Rank weighted | 77.2% (772/1,000) | 30.3% (234/772) | 23.4% | 33.90 |
| Silent | Win only | 65.7% (657/1,000) | 21.6% (142/657) | 14.2% | 36.88 |
| Silent | JoyRM | 66.8% (668/1,000) | 22.2% (148/668) | 14.8% | 36.85 |
| Silent | Rank weighted | 67.1% (671/1,000) | 23.4% (157/671) | 15.7% | 36.86 |

Of 1,331 starts won by both the rank-weighted and win-only policies, 107 moved from ordinary wins to highlights and 83 moved the other way. The remaining six net highlights came from starts won by only one policy. The intervals reflect variation across test openings. The study used one training run per arm.

### How much does the graph influence decisions?

Disabling graph inputs for the rank-weighted policy changed 153 of 941 [fixed choices](spirejoy/results/graph22-probe.json). Switching between rank-weighted and win-only objectives changed 13. Among the 355 fully mapped menus where graph support disagreed with the base choice, the direct term changed 109 picks. The learned adjustment reversed two changes and enabled 46 others. [Margin decomposition](spirejoy/results/graph22-margin.json)

A 128-opening discovery panel suggested a potential cost for Ironclad. We recorded a [confirmation plan](spirejoy/results/graph22-confirm-plan.json) before generating the remaining graph-off outcomes. The [872-opening follow-up](spirejoy/results/graph22-confirm.json) per hero kept the trained policy fixed and toggled the graph only at inference.

| Hero | Wins on / off | Highlights on / off | Win difference in points | Highlights per start difference in points |
| --- | ---: | ---: | ---: | ---: |
| Ironclad | 677 / 732 | 208 / 207 | −6.31 [−9.29, −3.44] | +0.11 [−3.33, +3.67] |
| Silent | 585 / 622 | 137 / 129 | −4.24 [−7.34, −1.15] | +0.92 [−1.61, +3.56] |

The primary follow-up measure was Ironclad highlights per start. The other outcomes are descriptive. Both heroes lost ordinary wins with the graph on. The intervals for additional highlights include zero. This toggle does not identify the effect of training without a graph.

## Offline replay

The local Apple Silicon package contains policy weights, simulator, scorer, calibration, a fixed-menu browser and evaluation summaries. From the extracted directory, run the following commands with the same hero name in both parts of the pipeline.

~~~sh
uv run --no-project python play.py Ironclad 112901008 --policy guide
uv run --no-project python play.py Silent 112303337 --policy guide | uv run --no-project python payout.py Silent
~~~

Available policies are `guide`, `standard`, `win`, `soft` (starting checkpoint), `off` (guide with graph inputs disabled) and `heavy` (guide with the direct coefficient doubled). Open `menus.html` to inspect the 941 draft choices. Source and aggregate results are tracked in Git. Weights, raw trajectories and the executable remain local. No installed assistant is modified.
