# SpireJoy · Graph 16

SpireJoy trains a shared deck-building and combat policy for Ironclad and Silent at A10. A directed knowledge graph provides context for draft choices. A separate rule-based model scores each completed run.

**Matching the graph weight during rollout and PPO updates reduced opposition to the graph.** On 941 fixed menus, the learned adjustment alone moved 6 choices toward lower graph support, down from 22 with a sudden change of weight. The full graph changed 43 choices, up from 23. The aligned model and the win-only control each produced 426 highlight wins in 2,000 starts. These offline results leave the quality target unmet.

## Architecture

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

  Frozen JoyRM 17 • final boss combat logs and outcome → one payout
  Joint update    • clipped PPO + KL + fork ranking on draft scores
```

Each bracket represents a visible entity or legal action. Card identity, upgrades and counts are retained. The first three Transformer blocks are frozen. The two trainable final blocks and their heads update together. At draft time, the model reads directed mean messages before block 3 and ten graph features per offer before block 4. The early gain is 128. Both graph paths can be switched off without changing any policy weights.

The graph reads the order of acquisition, outstanding needs and available support. A direct prior and a bounded learned adjustment modify the relative scores of mapped cards. A common offset preserves their total probability during training or their maximum logit during greedy play. Unknown cards and skip retain their local scores. The base network can still learn to skip.

The v0.115.0 graph has 183 nodes. The v0.111.0 solo simulator maps 165 context sources and 161 candidate cards. A matched identifier does not establish identical behavior across versions.

## Training

The two towers share a pretrained starting checkpoint with prior graph training. Each update uses 128 natural simulated runs, split evenly by hero. At 256 fixed menus, four policy streams try all 1,030 legal actions for a total of 4,120 continuations. Two streams follow the parent policy. Two mix graph support into subsequent draft decisions with weight 0.35 within the mapped options. A separate control uses the parent for all four streams.

Both towers learn from natural trajectories by clipped PPO with a KL penalty. The draft head also learns relative changes in score from paired fork returns, with the graph enabled and disabled. Forced choices and their continuations supply ranking labels only. As a result, combat receives little practice with builds rarely sampled by the parent.

[JoyRM 17](spirejoy/joyrm/joy17.py) traces productive generation, discard triggers, installed resources and redraws after exhaust. A hit shares one effective damage budget across its observed paths. The sole terminal payout is $R=W(0.10+0.90J^2)$. The win-only control uses $R=W$. Training excludes human decisions, card-specific preferences and bonuses for graph agreement, deck size, skipping or remaining health.

## Does the policy learn the graph?

A [factorial experiment](spirejoy/results/graph16-factorial.json) independently varied the direct graph weight during sampling and at the start of optimization. In the primary arm, the weight changed from 0 to 3.5. Before any gradient step, 329 of 2,427 sampled draft actions lay outside the PPO ratio interval and 161 were clipped. The gradient pressure persisted after shuffling run returns within each hero and reversed when changing the weight from 3.5 to 0. At a constant 3.5, all 2,469 starting ratios were inside the interval.

The [aligned arm](spirejoy/g16_matched.py) retains a strong dependence on the direct score. In 407 paired states with reversed graph preferences, the score difference moved in the graph's direction in 296 pairs. Keeping only the learned graph adjustment reduced this to 193, compared with 223 with all graph paths off. The graph summary also collapses some distinct functional roles. Current results do not establish that the policy learned when a synergy will pay off.

## Evaluation

Each arm used the same 1,000 held-out openings per hero and greedy decisions. The win-only and primary Joy arms both use the 0 to 3.5 schedule. Removing the graph at inference keeps the primary weights fixed. The graph-free update inherits the parent and the same fork menu selection. The graph-free expansion and the aligned arm are secondary analyses. Each configuration has a single training run.

| Hero | Policy | Wins / 1,000 | Highlights / wins | Highlights / starts | Mean winning deck |
|---|---|---:|---:|---:|---:|
| Ironclad | Win only, graph on | 822 | 268 / 822 (32.6%) | 26.8% | 34.21 |
| Ironclad | Joy, graph-free update | 820 | 241 / 820 (29.4%) | 24.1% | 33.98 |
| Ironclad | Primary Joy, graph off at inference | 815 | 258 / 815 (31.7%) | 25.8% | 34.05 |
| Ironclad | Primary Joy, 0 → 3.5 | 826 | 264 / 826 (32.0%) | 26.4% | 34.13 |
| Ironclad | Aligned Joy, 3.5 → 3.5 | 821 | 255 / 821 (31.1%) | 25.5% | 34.04 |
| Silent | Win only, graph on | 692 | 158 / 692 (22.8%) | 15.8% | 36.39 |
| Silent | Joy, graph-free update | 691 | 149 / 691 (21.6%) | 14.9% | 36.41 |
| Silent | Primary Joy, graph off at inference | 690 | 140 / 690 (20.3%) | 14.0% | 36.55 |
| Silent | Primary Joy, 0 → 3.5 | 694 | 150 / 694 (21.6%) | 15.0% | 36.44 |
| Silent | Aligned Joy, 3.5 → 3.5 | 695 | 171 / 695 (24.6%) | 17.1% | 36.33 |

[Pulse](spirejoy/pulse_reward.py) is a fixed evaluation proxy. It shares some combat evidence with JoyRM and provides no training signal. The aligned arm recorded 426 highlights in 1,516 wins (28.1%), below the 70% target. Against win-only, Silent gained 13 highlights and Ironclad lost 13. The combined difference per start was 0.00 percentage points (paired 95% interval −1.85 to +1.85). The interval covers variation across openings for these policies. Human enjoyment was not measured.

The offline package includes both policies and controls. The [replay reader](spirejoy/g16_overlap.py) resolves interleaved play events by instance ID. The original training archive remains frozen. Reproduction requires local simulation artifacts and the parent weights. No change to the live assistant is required.

[Full report, architecture and card tables](spirejoy/GRAPH16.md) · [Training](spirejoy/g16_fit.py) · [Graph](spirejoy/knowledge/README.md) · [PPO diagnostic](spirejoy/results/graph16-conflict.json) · [Feature audit](spirejoy/results/graph16-semantics.json) · [Primary results](spirejoy/results/graph16.json) · [Aligned results](spirejoy/results/graph16-aligned.json)
