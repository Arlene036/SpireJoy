# SpireJoy · Graph 19

SpireJoy trains a shared deck-building and combat policy for Ironclad and Silent at A10. A directed knowledge graph provides context for draft choices. A separate rule-based model scores each completed run.

The [current policy](spirejoy/g19_fit.py) earned **414 rule-defined highlights in 1,515 wins (27.3%)** across 2,000 unseen openings. The win-only control earned 396 in 1,530 wins (25.9%). The goal of more than 70% remains unmet. This experiment measures a fixed gameplay proxy. It has no human enjoyment labels.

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
  Joint update    • clipped PPO + KL + reliability-weighted ranking
  After Adam      • project draft score scale → check KL → accept or backtrack
```

Each bracket represents a visible entity or legal action. Card identity, upgrades and counts are retained. The first three Transformer blocks are frozen. The two trainable final blocks and their heads update together. At draft time, the model reads directed mean messages before block 3 and ten graph features per offer before block 4. The early gain is 128. Both graph paths can be switched off without changing any policy weights.

The graph reads the order of acquisition, outstanding needs and available support. A direct prior and a bounded learned adjustment modify the relative scores of mapped cards. A common offset preserves their total probability during training or their maximum logit during greedy play. Unknown cards and skip retain their local scores. The base network can still learn to skip.

The v0.115.0 graph has 183 nodes. The v0.111.0 solo simulator maps 165 context sources and 161 candidate cards. A matched identifier does not establish identical behavior across versions.

## Training

Each stage uses 64 simulated openings per hero. In the first stage, both towers learn from natural play and freely chosen actions after simulated forks. In the second stage the model keeps the trained combat tower, restores the original build tower and resets the graph adapters. The direct graph weight stays at 3.5 in collection and training.

The [collector](spirejoy/g18_collect.py) tries every legal option at 256 menus, including skip. Two paired streams of subsequent policy randomness per action yield 2,070 continuations over 1,035 options for the Joy arms. All four Joy treatments reuse these trajectories. The win-only control uses the same budget and trains on victory in both stages. Its trajectories may differ.

[JoyRM 17](spirejoy/joyrm/joy17.py) scores the completed run. It tracks productive generation, discard triggers, installed resources and redraws after exhaust. Each hit has a single effective damage budget. The Joy payout is $R=W(0.10+0.90J^2)$ and the control uses $R=W$. Training excludes human gameplay labels and bonuses for specific cards, graph agreement, deck size, skipping or remaining health.

Four full-batch Adam steps update the two towers together. The second-stage objective combines clipped PPO on natural decisions, KL penalties, and two ranking terms with coefficient 0.20 each. Ranking measures movement relative to the initial policy with and without the graph. Forced root actions only supply targets for ranking.

- For two paired return gaps $a,b$, multiply the weight of the comparison by $(a+b)^2 / [(a+b)^2+(a-b)^2]$. Give double ties zero weight and normalize the remaining weights. This heuristic discounts inconsistent outcomes.
- Center the untempered base logits within the mapped cards in each training menu. Regress the pooled vector on its initial value. If the slope exceeds one, divide the draft projection weights by that slope before checking KL. This limits global sharpening while allowing individual choices to change.

## Matched evaluation

The three policies in the [main evaluation](spirejoy/results/graph19.json) use the same 1,000 A10 openings per hero with greedy decoding and the graph enabled. Each policy has one fit. A highlight requires victory and a [Pulse score](spirejoy/pulse_reward.py) at or above a frozen hero-specific 75th percentile. Pulse shares some evidence with JoyRM and is used only for evaluation.

| Hero | Objective | Wins/starts | Highlights/wins | Highlights/starts | Mean deck at victory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ironclad | Win only | 83.6% (836/1000) | 28.7% (240/836) | 24.0% (240/1000) | 34.27 |
| Ironclad | Joy, unmodified fit | 82.0% (820/1000) | 30.6% (251/820) | 25.1% (251/1000) | 34.3 |
| Ironclad | Joy, both interventions | 82.8% (828/1000) | 30.6% (253/828) | 25.3% (253/1000) | 34.12 |
| Silent | Win only | 69.4% (694/1000) | 22.5% (156/694) | 15.6% (156/1000) | 36.59 |
| Silent | Joy, unmodified fit | 68.4% (684/1000) | 25.1% (172/684) | 17.2% (172/1000) | 36.62 |
| Silent | Joy, both interventions | 68.7% (687/1000) | 23.4% (161/687) | 16.1% (161/1000) | 36.65 |

The difference in highlights per start for the joint treatment is **+0.90 [-0.90, +2.75] percentage points** against win-only and **-0.45 [-1.80, +0.90] points** against the unmodified Joy fit. Brackets show 95% intervals from 5,000 paired bootstrap samples over seeds, stratified by opening block. They exclude training variance.

## Does the policy use the graph?

At [941 fixed draft menus](spirejoy/results/graph19-probe.json), switching off the graph changes 60 choices. Switching off only the direct prior changes 48. Reversing early message direction changes zero choices while retaining the direction-sensitive aggregate features. The [factorial diagnostic](spirejoy/results/graph19-paths.json) isolates four components across all 16 combinations.

In a [256-opening inference comparison](spirejoy/results/graph19-weight.json), 190 openings diverged when the graph was switched off. The first differing card had a connection to the existing deck in 183 graph-enabled cases and 85 graph-disabled cases. In winning runs, direct resource transfer followed by damage or absorbed block was observable in only 6 and 5 cases respectively. The [tracer](spirejoy/g19_follow.py) can miss generated cards, indirect scaling and multi-step effects. Both the standard and doubled graph weights produced 48 highlights. The graph-disabled policy produced 45.

An additional [1,560 continuations](spirejoy/results/graph19-retest.json) use eight policy streams on 48 disputed training menus. The graph favorite beats the parent pick on mean terminal reward in 23 cases, loses in 19 and ties in 6. This checks repeated execution on known states. The main evaluation uses unseen starts.

[Paired outcomes](spirejoy/results/graph19-split.json) separate execution risk from differences in the quality of wins. Both alternatives won in 56.25% of paired continuations. Those pairs contributed +0.0052 to the overall mean reward difference (95% interval −0.0025 to +0.0133). Only the graph favorite won in 7.29% and only the original choice won in 13.80%. Together the one-sided wins contributed −0.0168. These exploratory estimates apply to disputed decisions under the original continuation policy.

## Reproduction

The [experiment report](spirejoy/GRAPH19.md) includes community pick rates, component tests, training equations and the full command sequence. Reproduction needs local parent checkpoints, simulation records, the matching game-free simulator build and the pinned terminal reader. Git tracks source and aggregates. No deployed assistant is changed.

With those prerequisites, run the following from the spirejoy directory.

~~~sh
uv run --locked --with torch python g19.py fit
uv run --locked python g19_run.py 7
uv run --locked python g19.py eval
~~~

The local offline archive runs both heroes. After extraction, compare the same opening with these commands.

~~~sh
uv run --no-project python play.py Silent 109303000 --policy guide
uv run --no-project python play.py Silent 109303000 --policy off
~~~
