# SpireJoy · Graph 14

SpireJoy jointly trains an A10 deck-building and combat policy for Ironclad and Silent. A directed knowledge graph adjusts the ranking of offers using the deck already held. A separate rule-based model scores the finished run from combat evidence.

**The graph changes card choices. Its benefit remains uncertain.** With the same 4× weights, enabling the graph changed at least one choice on 195 of 256 hero starts. Ironclad lost nine wins and three highlights. Silent gained four wins and one highlight. The combined result was 56 highlight wins with the graph, 58 without it and 54 for the matched win-only update.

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
  [raw A] [raw B] [raw C] [raw skip]  ← base tower
       │       │       │       │
  [ + ΔA ] [ + ΔB ] [ + ΔC ]   │      ← graph effect × k
       └───────┬───────┘       │
   keep mapped card mass       │      ← fixed sum in training
   keep mapped card max        │      ← fixed max in greedy play
       │       │       │       │
      [A]     [B]     [C]    [skip]   → pick one legal action

  Frozen JoyRM 16 • final boss combat logs and outcome → one payout
  Joint update    • clipped PPO + KL + fork ranking on draft scores
```

Each bracket represents a visible entity or legal action. Card identity, upgrades and counts are retained. The first three Transformer blocks are frozen. The two trainable final blocks and their heads update together. At draft time, the model reads directed mean messages before block 3 and ten graph features per offer before block 4. The early gain is 128. Both graph paths can be switched off without changing any policy weights.

For supported offers, the actor scales the learned graph adjustment by a factor of 1, 4 or 8. A shared offset preserves their total probability during sampling and their maximum score in greedy evaluation. This keeps unsupported scores and the local take-or-skip decision unchanged. The underlying policy still learns when to skip.

The v0.115.0 graph maps to 165 context sources and 161 candidate cards in the v0.111.0 solo simulator. A name match does not establish identical behavior across versions.

## Training

The policy starts from a shared checkpoint with prior graph and reward training. This update uses 128 new simulated runs, split evenly between heroes. At 384 draft states the sampler tries all 1,555 legal options twice, yielding 3,110 continuations. Only natural actions enter clipped PPO. The additional loss ranks changes in pairwise draft scores against simulated return differences, with equal weight on the graph-on and graph-off paths.

The separate [JoyRM 16](spirejoy/JOYRM16.md) evaluates observed output, support, synergy, realization, resource conversion and reuse in the last two boss encounters of a win. Its terminal payment is $R=W(0.10+0.90J^2)$. The matched control uses $R=W$ for the current update. No human actions, card-specific preference targets, graph agreement, deck-size bonuses, skip rewards or remaining-health rewards enter training.

## Evaluation

Each policy plays the same 128 held-out openings per hero. A highlight is a win above a frozen role-specific Pulse threshold. Pulse shares combat evidence with JoyRM. **These are rule-based proxies. Human enjoyment was not measured.** The 4× model achieved 29.3% highlights among wins, below the 70% goal. The difference in highlights per start against the matched win-only control was +0.8 percentage points with a paired 95% interval of −4.7 to +6.2.

| Hero | Policy | Wins | Highlights per win | Highlights per start | Cards on wins | Skipped offers |
|---|---|---|---|---|---|---|
| Ironclad | 1× W | 109/128 · 85.2% | 33/109 · 30.3% | 33/128 · 25.8% | 34.3 | 527/2867 · 18.4% |
| Ironclad | 1× | 111/128 · 86.7% | 35/111 · 31.5% | 35/128 · 27.3% | 34.4 | 531/2849 · 18.6% |
| Ironclad | 4× W | 105/128 · 82.0% | 36/105 · 34.3% | 36/128 · 28.1% | 34.7 | 497/2873 · 17.3% |
| Ironclad | 4× off | 110/128 · 85.9% | 37/110 · 33.6% | 37/128 · 28.9% | 34.4 | 525/2854 · 18.4% |
| Ironclad | 4× | 101/128 · 78.9% | 34/101 · 33.7% | 34/128 · 26.6% | 34.7 | 509/2813 · 18.1% |
| Ironclad | 4× at test only | 100/128 · 78.1% | 27/100 · 27.0% | 27/128 · 21.1% | 34.6 | 478/2819 · 17.0% |
| Silent | 1× W | 84/128 · 65.6% | 21/84 · 25.0% | 21/128 · 16.4% | 36.7 | 527/2606 · 20.2% |
| Silent | 1× | 86/128 · 67.2% | 19/86 · 22.1% | 19/128 · 14.8% | 36.6 | 524/2604 · 20.1% |
| Silent | 4× W | 88/128 · 68.8% | 18/88 · 20.5% | 18/128 · 14.1% | 36.8 | 514/2602 · 19.8% |
| Silent | 4× off | 86/128 · 67.2% | 21/86 · 24.4% | 21/128 · 16.4% | 36.8 | 511/2611 · 19.6% |
| Silent | 4× | 90/128 · 70.3% | 22/90 · 24.4% | 22/128 · 17.2% | 36.6 | 503/2589 · 19.4% |
| Silent | 4× at test only | 80/128 · 62.5% | 22/80 · 27.5% | 22/128 · 17.2% | 37.0 | 527/2605 · 20.2% |
| Ironclad | 8× W | 105/128 · 82.0% | 31/105 · 29.5% | 31/128 · 24.2% | 34.5 | 489/2851 · 17.2% |
| Ironclad | 8× off | 103/128 · 80.5% | 32/103 · 31.1% | 32/128 · 25.0% | 34.7 | 484/2838 · 17.1% |
| Ironclad | 8× | 106/128 · 82.8% | 33/106 · 31.1% | 33/128 · 25.8% | 34.5 | 492/2872 · 17.1% |
| Ironclad | 8× at test only | 89/128 · 69.5% | 23/89 · 25.8% | 23/128 · 18.0% | 34.9 | 474/2820 · 16.8% |
| Silent | 8× W | 89/128 · 69.5% | 20/89 · 22.5% | 20/128 · 15.6% | 36.7 | 516/2587 · 19.9% |
| Silent | 8× off | 88/128 · 68.8% | 21/88 · 23.9% | 21/128 · 16.4% | 36.8 | 517/2602 · 19.9% |
| Silent | 8× | 89/128 · 69.5% | 23/89 · 25.8% | 23/128 · 18.0% | 36.5 | 518/2595 · 20.0% |
| Silent | 8× at test only | 64/128 · 50.0% | 13/64 · 20.3% | 13/128 · 10.2% | 36.2 | 497/2547 · 19.5% |

The exploratory 8× training run produced 56 highlight wins in 256 starts, compared with 53 when disabled and 51 with win-only training. The paired 95% interval for the difference against win-only training was −2.0 to +5.9 percentage points. This follow-up reused the same openings and needed a finer optimizer step search.

On 941 fixed menus the 1×, 4× and exploratory 8× trained models changed 23, 60 and 23 choices respectively when the graph was toggled. Larger multipliers can force smaller optimizer steps under the same KL budget. Increasing the multiplier only at inference reduced wins on the 1× model from 197 to 180 at 4× and 153 at 8×.

[Report and architecture](spirejoy/GRAPH14.md) · [Training](spirejoy/g14_fit.py) · [Graph](spirejoy/knowledge/README.md) · [Paired results](spirejoy/results/graph14.json) · [First-disagreement replays](spirejoy/results/graph14-first.json) · [Exploratory 8× results](spirejoy/results/graph14-dose.json)

The local Apple Silicon package includes 14 policy settings, the simulator, the scorer, a fixed-menu browser and 48 first-disagreement reviews covering 192 legal actions. The default offline policy is `split`. Compare `--policy strong` with `--policy soff` for the 4× intervention. The repository contains code and aggregate results. Weights, original logs, recordings and game assets remain local. The live game assistant is unchanged.
