# SpireJoy · Graph 23

SpireJoy tests how a *Slay the Spire 2* agent can learn a build and execute it in combat. A directed knowledge graph influences card choices. A separate deterministic reward model scores the last two boss fights at the end of a simulated run. Each branch tries one legal draft action, then either one or both policy towers explore the remaining game.

**The separate-exploration JoyRM policy recorded 373 rule-defined highlights in 1,413 wins over 2,000 A10 starts.** Its highlight rate among wins was 26.40%, below the target of over 70%. The difference in highlights per start against the matched win-only arm was -0.25 percentage points (paired 95% interval -1.85 to +1.30). Human enjoyment was not measured.

[Results](spirejoy/GRAPH23.md) · [Experiment plan](spirejoy/GRAPH23_PLAN.md) · [Methods](spirejoy/GRAPH23_METHOD.md) · [Training](spirejoy/g23_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [JoyRM](spirejoy/joyrm/joy17.py) · [Evaluation](spirejoy/results/graph23.json)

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
  Training arms   • win W  |  guide and joint W(.02+.98F⁴)
  Joint update    • clipped PPO + KL + reliability-weighted ranking
  After Adam      • project draft score scale → check KL → accept or backtrack
```

Both heroes use the same policy. The two towers share three frozen Transformer blocks. Each tower learns a final block and its own action heads. On draft menus, the graph injects directed messages after block two and ten features per candidate after block three. Graph parameters stay frozen. The v0.115.0 graph maps 165 source cards and 161 target cards into the v0.111.0 simulator. Relics enter the policy as ordinary tokens.

The direct graph coefficient is 3.5. Reranking preserves the total probability of mapped cards during sampling and the maximum score of mapped cards at greedy inference. The underlying policy controls the decision to skip.

## Reward and training

The scorer receives the outcome and combat events. It has no access to policy scores, graph features or branch identifiers. Its style bonus takes the maximum across strength, burst, exhaust cycles, discard cycles, poison and shivs. Losing runs receive zero. No direct reward is attached to specific cards, graph agreement, deck size, skipping or remaining health. Training excludes human decisions and ratings.

~~~text
P = 0.30 output + 0.25 engine + 0.25 synergy + 0.20 realization
J = min(1, 0.50 P + 0.25 conversion + 0.25 reuse + 0.15 max(style))
raw_rule       = W × (0.10 + 0.90 J²)
win            = W
guide, joint   = W × (0.02 + 0.98 F_hero(raw_rule)⁴)

L = 0.55 draft + 0.20 other_build + 0.25 combat
  + 0.20 rank_with_graph + 0.20 rank_without_graph
~~~

[Calibration](spirejoy/g22_reward.py) assigns each win its percentile among simulated wins from disjoint training openings for that hero. Each policy loss combines clipped PPO and a KL penalty. Ranking compares relative score changes for legal options using paired return differences, downweighting inconsistent comparisons.

All three arms start from the same checkpoint and take eight Adam steps. We sampled two menus per training opening for 64 openings per hero. One prioritized strong graph support and low policy probability. The other was sampled from the remaining menus. We tried all 1,043 legal actions across 256 menus, including skips. The forced root contributes to ranking only. Every arm uses 4,172 continuations, four per option. Separate exploration samples each tower twice with its partner acting greedily. Simultaneous exploration samples both together four times and uses the first two runs for PPO. Both towers update in every arm. [Sample audit](spirejoy/results/graph23-samples.json) · [Continuation analysis](spirejoy/results/graph23-cross.json) · [Draft and other decisions](spirejoy/results/graph23-split.json)

## Independent evaluation

All three main arms use the graph. The win-only arm uses the same simulations as the separate-exploration JoyRM arm. The simultaneous arm changes the sampling recipe while retaining the same terminal utility. [Pulse](spirejoy/pulse_reward.py) evaluates highlights with a fixed threshold for each hero. It shares combat signals with JoyRM.

| Hero | Reward and exploration | Wins | Highlights/win | Highlights/start | Mean cards on wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Ironclad | Win only, separate | 77.4% (774/1,000) | 31.3% (242/774) | 24.2% | 33.85 |
| Ironclad | JoyRM, simultaneous | 76.3% (763/1,000) | 31.5% (240/763) | 24.0% | 33.96 |
| Ironclad | JoyRM, separate | 76.2% (762/1,000) | 30.1% (229/762) | 22.9% | 33.91 |
| Silent | Win only, separate | 64.4% (644/1,000) | 21.1% (136/644) | 13.6% | 36.73 |
| Silent | JoyRM, simultaneous | 65.0% (650/1,000) | 20.0% (130/650) | 13.0% | 36.49 |
| Silent | JoyRM, separate | 65.1% (651/1,000) | 22.1% (144/651) | 14.4% | 36.81 |

The difference in highlights per start for separate versus simultaneous JoyRM exploration was +0.15 percentage points (paired 95% interval -1.50 to +1.80). Among 1,287 starts won by both the separate JoyRM and win-only arms, 91 moved from ordinary to highlight wins and 101 moved the other way. Intervals cover test openings. Each training recipe was fitted once.

### Does the policy retain graph preferences?

Turning off the graph for the separate JoyRM policy changed 152 of 941 [fixed decisions](spirejoy/results/graph23-probe.json). Switching to the matched win-only policy changed eight. Before fine-tuning, the graph changed 166 decisions. On those 166 menus, the separate JoyRM policy retained the graph-promoted action 132 times with the graph present and six times with the graph removed. The win-only policy retained the same six actions without the graph. This test compares behavior after fine-tuning. It cannot isolate the effect of training from scratch without a graph. [Retention](spirejoy/results/graph23-retention.json) · [Inference toggles on 128 starts per hero](spirejoy/results/graph23-subset.json)

## Offline replay

The local Apple Silicon archive contains the policy weights, simulator, reward model, calibration, examples, evaluation tables and a browser for 941 menus. From the extracted directory, restore execute permission on the simulator if needed. Use the same hero name for both programs.

~~~sh
uv run --no-project python play.py Ironclad 113303000 --policy guide
uv run --no-project python play.py Silent 113303000 --policy guide | uv run --no-project python payout.py Silent
~~~

Available policies are `guide` (separate exploration), `joint` (simultaneous exploration), `win`, `soft` (starting checkpoint), `off` (guide without the graph at inference) and `heavy` (guide with the direct coefficient doubled). Open `menus.html` for fixed-state comparisons. Git tracks code and aggregates. Weights, raw trajectories and the local executable stay on the research machine. The package leaves the installed assistant unchanged.
