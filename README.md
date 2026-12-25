# SpireJoy · Graph 24

SpireJoy studies whether a *Slay the Spire 2* agent can follow up on an early card choice and use the resulting combination in combat. A directed card graph guides the policy and selects later draft menus for extra simulation. A separate rule model scores the last two boss fights at the end of a run.

**The graph exposed the agent to more potential combinations.** Of 959 follow-up opportunities, 457 graph-selected menus offered a related card, compared with 234 randomly selected menus of matching width. Yet the two trained policies picked different actions on only 9 of 941 fixed menus.

[Policy and loss](spirejoy/GRAPH24_METHOD.md) · [Experiment design](spirejoy/GRAPH24_PLAN.md) · [Full results and card frequencies](spirejoy/GRAPH24.md) · [Paired evaluation](spirejoy/results/graph24.json) · [Knowledge graph](spirejoy/knowledge/README.md) · [JoyRM](spirejoy/joyrm/joy17.py)

## Independent A10 evaluation

The graph-location policy recorded **369 rule-defined highlights in 1,422 wins** over 2,000 starts. Its highlight fraction among wins was 25.95%, below the target of over 70%. The difference in highlights per start was +0.25 percentage points (paired 95% interval -1.40 to +1.90) against win-only training and +0.20 percentage points (paired 95% interval -0.60 to +1.05) against random locations. Pulse evaluates observed combat events. No independent human enjoyment rating is available.

| Hero | Training | Wins | Highlights/wins | Highlights/starts | Cards/win |
| --- | --- | --- | --- | --- | --- |
| Ironclad | Win only | 79.2% (792/1,000) | 28.4% (225/792) | 22.5% | 33.84 |
| Ironclad | Random locations | 78.4% (784/1,000) | 29.1% (228/784) | 22.8% | 33.89 |
| Ironclad | Graph locations | 78.5% (785/1,000) | 29.6% (232/785) | 23.2% | 33.75 |
| Silent | Win only | 63.0% (630/1,000) | 22.1% (139/630) | 13.9% | 36.90 |
| Silent | Random locations | 64.3% (643/1,000) | 21.3% (137/643) | 13.7% | 36.80 |
| Silent | Graph locations | 63.7% (637/1,000) | 21.5% (137/637) | 13.7% | 36.69 |

All three policies use the same graph during training and evaluation. The win-only arm uses the same graph-selected simulations as the graph-location arm. The random-location arm changes where the second menu is explored and uses the same quality objective. All three share the opening seeds, starting weights, legal action budget and optimizer settings. The intervals resample matched opening seeds within two test blocks, keeping heroes together. Each model was fitted once.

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

  INITIALIZATION  • identical frozen snapshot with draft head scaled by 0.30
  FIXED           • graph messages, gate, projection, mixer and prior
  TRAINABLE       • Block 4B, Block 4C and their policy heads

  Frozen JoyRM 17 • last two boss logs + outcome → J
  Training arms   • win W  |  guide and random W(.02+.98F⁴)
  Joint update    • clipped PPO + KL + two-stage ranking
  After Adam      • project draft score scale → check KL → accept or backtrack
```

Both heroes use one policy with three frozen Transformer blocks and one trainable block per tower. At draft time, the graph supplies directed messages after block two and ten features per candidate after block three. The v0.115.0 graph maps 165 source cards and 161 candidate cards into the v0.111.0 simulator. Relics are policy tokens. The graph contains card nodes only. Its direct coefficient is 3.5. Reranking preserves total probability over mapped cards during sampling and their maximum score at greedy inference. The underlying policy controls skipping.

## Reward and training

The scorer sees the outcome and combat events. Its style bonus takes the maximum over strength, burst, exhaust cycles, discard cycles, poison and shivs. It receives no graph edges or policy scores. Training excludes human action labels and ratings. There are no direct rewards for specific cards, graph agreement, deck size, skipping or remaining health.

~~~text
P = 0.30 output + 0.25 engine + 0.25 synergy + 0.20 realization
J = min(1, 0.50 P + 0.25 conversion + 0.25 reuse + 0.15 max(style))
raw_rule      = W × (0.10 + 0.90 J²)
win           = W
guide, random = W × (0.02 + 0.98 F_hero(raw_rule)⁴)

L = 0.55 draft + 0.20 other_build + 0.25 combat
  + 0.20 rank_with_graph + 0.20 rank_without_graph
~~~

[Calibration](spirejoy/g22_reward.py) places a win among simulated reference wins for that hero from disjoint training openings. Each policy loss combines clipped PPO and a KL penalty. Ranking compares the change in legal action scores. The two quality arms allocate 30% of ranking weight to differences in win probability and 70% to differences between paired wins.

For each of 64 training openings per hero, we selected two initial menus and tried every legal action, including skip. Each of the 1,043 choices led to a greedy continuation. We considered up to four later draft menus and matched the number of actions at the random and graph-selected locations. Every arm tested 3,878 follow-up actions. Coincident locations shared a replay. The 84 choices without a later offer kept their greedy outcome. Forced choices contribute to ranking only. Both towers receive eight joint Adam updates.

[Sampling](spirejoy/g24_sample.py) · [Replay checks](spirejoy/g24_data.py) · [Ranking](spirejoy/g24_batches.py) · [Training](spirejoy/g24_fit.py) · [Evaluation](spirejoy/g24_eval.py)

## Diagnostics

Removing the graph changed 150 of 941 top choices. Of 166 decisions where the starting policy changed its choice when given the graph, the trained policy kept 138 graph-promoted choices with the graph and eight without it. The starting policy had already been exposed to the graph. The experiment cannot determine the effect of training from scratch without one.

[Fixed menus](spirejoy/results/graph24-probe.json) · [Graph retention](spirejoy/results/graph24-retention.json) · [Second-menu decisions](spirejoy/results/graph24-learning.json) · [Legal play opportunities](spirejoy/results/graph24-legal-24.json) · [Gradient checks](spirejoy/results/graph24-conflict.json)

## Offline replay

The local Apple Silicon archive contains the simulator, weights, scorer, calibration, example outcomes and an offline viewer. From its extracted directory, restore execute permission on the simulator if needed and run

~~~sh
uv run --no-project python play.py Ironclad 114303000 --policy guide
uv run --no-project python play.py Silent 114303000 --policy guide | uv run --no-project python payout.py Silent
~~~

Use `guide` for graph-selected locations, `random` for random locations and `win` for the matched win-only control. The `off` and `heavy` variants disable the graph or double the direct coefficient at inference. Open `menus.html` for fixed-state comparisons. Git tracks code and aggregate results. The local archive leaves the installed assistant unchanged.
