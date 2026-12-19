# SpireJoy · Graph 17

SpireJoy trains a shared deck-building and combat policy for Ironclad and Silent at A10. A directed knowledge graph provides context for draft choices. A separate rule-based model scores each completed run.

The [policy](spirejoy/g17_fit.py) learns from autonomous play after trying every legal draft option at selected menus. On 2,000 held-out starts, the joint Joy policy recorded **369 highlights in 1,512 wins (24.4%)**. The win-only policy recorded 367 highlights in 1,521 wins (24.1%). The target of over 70% remains unmet.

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

The parent policy plays 128 simulated A10 runs, 64 per hero. At two menus per run, the simulator tries all 1,028 legal options across the 256 menus, including skip. Every option gets two continuations with independent streams of policy randomness. The forced action is excluded from PPO. Its mean terminal return supervises relative score changes on both the graph-enabled and graph-disabled paths.

Both towers train for four full-batch Adam steps. Half of each module's PPO weight goes to natural decisions. The other half goes to subsequent voluntary actions sampled within the continuations. Each continuation uses the other return for the same intervention as its baseline. The graph coefficient stays at 3.5 during collection and optimization. Rollout probabilities are checked before the first update.

[JoyRM 17](spirejoy/joyrm/joy17.py) is an independent rule-based scorer. It traces productive generation, discard triggers, installed resources and redraws after exhaust. Each hit shares one effective damage budget across observed paths. One terminal payout uses $R=W(0.10+0.90J^2)$. The win-only control uses $R=W$. Training excludes human decisions and bonuses for particular card names, graph agreement, deck size, skip or health.

## What the graph contributes

On 941 fixed menus, enabling all graph terms changes 35 top choices, 34 toward stronger support. The learned correction on its own moves 7 toward stronger support and 16 away. These directions describe the model's behavior. They do not establish which move is better. In the [paired simulation audit](spirejoy/results/graph17-reliability.json), 445 of 862 strictly ordered pairs keep their Joy ranking on a second continuation. This limits what can be inferred from a single fork.

## Evaluation

All groups use the graph and identical held-out openings. The natural PPO group uses fork comparisons for draft ranking but updates both towers with PPO only on natural decisions. The other two groups include autonomous continuations. Each configuration has one training run.

| Hero | Group | Wins/1,000 | Highlights/wins | Highlights/starts | Mean winning deck |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ironclad | Win only, both towers | 838 | 27.1% (227/838) | 22.7% | 34.22 |
| Ironclad | Joy, natural PPO | 843 | 27.8% (234/843) | 23.4% | 34.36 |
| Ironclad | Joy, both towers | 837 | 27.6% (231/837) | 23.1% | 34.32 |
| Silent | Win only, both towers | 683 | 20.5% (140/683) | 14.0% | 36.47 |
| Silent | Joy, natural PPO | 678 | 23.2% (157/678) | 15.7% | 36.51 |
| Silent | Joy, both towers | 675 | 20.4% (138/675) | 13.8% | 36.53 |

[Pulse](spirejoy/pulse_reward.py) is a fixed evaluation proxy. It shares some combat evidence with JoyRM and supplies no training signal. The highlight rate per start differs from the win-only policy by +0.10 percentage points (paired 95% interval -1.40 to +1.60). This interval covers variability across openings for these policies. Human enjoyment was not measured.

The Silent recorded 157 highlights with natural PPO and 138 with PPO on both natural and post-fork decisions. The paired change per start was −1.90 percentage points (95% interval −3.40 to −0.40). The result needs replication across training runs.

The offline bundle includes the simulator, policies, graph parameters, reward scorer and a same-menu comparison page. Reproduction requires local simulation artifacts and parent weights. The live assistant is unchanged.

[Full report and card tables](spirejoy/GRAPH17.md) · [Training data](spirejoy/results/graph17-training.json) · [Knowledge graph](spirejoy/knowledge/README.md) · [Results](spirejoy/results/graph17.json) · [Graph ablation](spirejoy/results/graph17-dose.json) · [Decision tests](spirejoy/results/graph17-probe.json)
