# SpireJoy · Graph 20

SpireJoy trains one policy for Ironclad and Silent at A10. It tests whether predicting the function of a card pair and its later combat effects helps the agent build a coherent deck. The directed knowledge graph informs draft decisions. An independent rule-based reward model evaluates the final run.

The [main policy](spirejoy/g20_fit.py) recorded **410 rule-defined highlights in 1,544 wins (26.6%)** in 2,000 held-out simulations. Win-only training produced 391 in 1,525 wins (25.6%). The target of more than 70% remains unmet. Human enjoyment has not been measured in this trial.

[Full report](spirejoy/GRAPH20.md) · [Policy code](spirejoy/g20_fit.py) · [Graph](spirejoy/knowledge/README.md) · [Terminal scorer](spirejoy/joyrm/joy17.py) · [Paired estimates](spirejoy/results/graph20.json)

## Policy and training-only readout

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

  TRAINING ONLY   • read two normalized Build Tower outputs
       [offer A]              [held B / mean over upgrade variants]
           │                      │
           └── shared 256 → 32 ───┘   tanh
                   [u][v][u ⊙ v]       96
                   ├─ linear → 7 sigmoid event probabilities
                   └─ linear → 2 × 39 softmax role distributions
  Fit head → freeze head → send auxiliary gradients into build and graph
```

Each bracket represents a visible entity or legal action. Card identity, upgrades and counts are retained. The first three Transformer blocks are frozen. The two trainable final blocks and their heads update together. At draft time, the model reads directed mean messages before block 3 and ten graph features per offer before block 4. The early gain is 128. Both graph paths can be switched off without changing any policy weights.

The graph reads the order of acquisition, outstanding needs and available support. A direct prior and a bounded learned adjustment modify the relative scores of mapped cards. A common offset preserves their total probability during training or their maximum logit during greedy play. Unknown cards and skip retain their local scores. The base network can still learn to skip.

The v0.115.0 graph has 183 nodes. The v0.111.0 solo simulator maps 165 context sources and 161 candidate cards. A matched identifier does not establish identical behavior across versions.

## Training

Each stage uses 64 simulated openings per hero. In the first stage, both towers learn from natural play and freely chosen actions after simulated forks. In the second stage the model keeps the trained combat tower, restores the original build tower and resets the graph adapters. The direct graph weight stays at 3.5 in collection and training.

The [collector](spirejoy/g18_collect.py) tries every legal option at 256 menus per stage, including skip. Two paired continuations per action give [2,056 trajectories](spirejoy/results/graph20-labels-first.json) in stage one and [2,070](spirejoy/results/graph20-labels-second.json) in stage two, covering 2,063 actions in total for the Joy arms. The Joy treatments share these trajectories. The win-only control uses the same budget and trains on victory in both stages. Its trajectories may differ.

[JoyRM 17](spirejoy/joyrm/joy17.py) scores the completed run. It tracks productive generation, discard triggers, installed resources and redraws after exhaust. Each hit has a single effective damage budget. The Joy payout is $R=W(0.10+0.90J^2)$ and the control uses $R=W$. Training excludes human gameplay labels and bonuses for specific cards, graph agreement, deck size, skipping or remaining health.

Four full-batch Adam steps update the two towers together. The second-stage objective combines clipped PPO on natural decisions, KL penalties, and two ranking terms with coefficient 0.20 each. Ranking measures movement relative to the initial policy with and without the graph. Forced actions supply labels for ranking and auxiliary tasks. PPO uses natural decisions.

- For two paired return gaps $a,b$, multiply the weight of the comparison by $(a+b)^2 / [(a+b)^2+(a-b)^2]$. Give double ties zero weight and normalize the remaining weights. This heuristic discounts inconsistent outcomes.
- Center the untempered base logits within the mapped cards in each training menu. Regress the pooled vector on its initial value. If the slope exceeds one, divide the draft projection weights by that slope before checking KL. This limits global sharpening while allowing individual choices to change.


The [auxiliary readout](spirejoy/g20_aux.py) uses normalized candidate and held-card states, averaging upgrade variants of the held name. It predicts the directed roles of linked pairs and seven observed outcomes including resource transfer, productive damage or absorbed block, and repetition across bosses.

The readout learns on frozen parent representations for 36 steps. Training then freezes the readout and returns the auxiliary gradient to the build and graph layers. It combines five times the mean observed-event binary cross entropy with directional role cross entropy. Each affected parameter group's auxiliary gradient norm is capped at half the main gradient norm before Adam. A failure pays zero terminal reward and contributes no fabricated boss events. The actor never needs the readout at inference.

## Evaluation

All three main policies use the graph and the same 1,000 openings per hero. [Pulse](spirejoy/pulse_reward.py) counts a highlight when a victory meets a fixed hero-specific threshold from historical simulated wins. Pulse shares evidence with JoyRM. Its scores are used only for evaluation.

| Hero | Objective | Wins/starts | Highlights/wins | Highlights/starts | Mean winning deck size |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ironclad | Win only | 82.9% (829/1000) | 29.9% (248/829) | 24.8% (248/1000) | 34.08 |
| Ironclad | Joy without auxiliary training | 83.4% (834/1000) | 31.2% (260/834) | 26.0% (260/1000) | 34.03 |
| Ironclad | Joy + functional roles | 83.7% (837/1000) | 31.1% (260/837) | 26.0% (260/1000) | 34.08 |
| Silent | Win only | 69.6% (696/1000) | 20.5% (143/696) | 14.3% (143/1000) | 36.78 |
| Silent | Joy without auxiliary training | 71.1% (711/1000) | 21.0% (149/711) | 14.9% (149/1000) | 36.68 |
| Silent | Joy + functional roles | 70.7% (707/1000) | 21.2% (150/707) | 15.0% (150/1000) | 36.69 |

The change in highlights per start is **+0.95 [-0.90, +2.75] percentage points** relative to win-only training and **+0.05 [-0.55, +0.70] points** relative to Joy training without the auxiliary tasks. Brackets show 95% paired bootstrap intervals across openings. There is one training run per treatment. Both control policies hit the turn limit on the same Silent opening at floor 27. Both runs count as losses. Removing that opening from all three groups leaves the highlight counts unchanged.

## Does the policy use what it learns?

- At [941 fixed draft states](spirejoy/results/graph20-probe.json), disabling the graph changed 61 choices. Changing only the auxiliary supervision from true to shuffled role tags changed one. With the graph disabled, adding the auxiliary tasks changed no top choice.
- In [256 matched openings](spirejoy/results/graph20-follow.json), toggling the graph changed a draft choice in 188. At the first divergence, the enabled policy took a linked card in 183 cases and the disabled policy in 87. The [direct tracer](spirejoy/g19_follow.py) found resource transfer followed by a combat outcome from those pairs in 8 and 7 wins respectively. It can miss generated cards, passive effects and long causal chains.
- On [550 observable pair outcomes](spirejoy/results/graph20-predict.json), 25 showed direct payoff. Payoff Brier error was 0.04031 with functional labels and 0.04118 with shuffled labels. The paired interval for the difference includes zero. The 46 observations of pairs absent from training had no positive payoffs. Generalization to productive novel pairs remains open.
- The [weight check](spirejoy/results/graph20-towers.json) found identical combat tensors across the Joy treatments. Learning on the same trajectories limits adaptation to new decks.

## Offline use

The local research archive contains the simulator, five policy checkpoints, six configurations, the independent scorer, a browser for 941 menus and a four-run diagnostic review. After extracting it on the build machine, run

~~~sh
uv run --no-project python play.py Silent 110303000 --policy guide
uv run --no-project python play.py Silent 110303000 --policy off
~~~

Git tracks code and aggregates. Reproduction needs the local simulation records, parent checkpoints, compatible engine and pinned scoring archive described in the [experiment report](spirejoy/GRAPH20.md). The in-game assistant remains unchanged.
