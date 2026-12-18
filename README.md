# SpireJoy · Graph 15

SpireJoy jointly trains a deck-building and combat policy for Ironclad and Silent at A10. A directed knowledge graph adjusts card offers from the current deck. An independent rule-based reward model scores the completed run.

**The policy uses the graph at decision time. Transfer into the base policy is small.** Removing the graph changes 22 of 941 choices at weight 3.5 and 37 at weight 5. With graph inputs removed from both trained actors, each differs from the no-graph update on just two choices. A stronger direct prior increases sensitivity, but the matched runs give no clear evidence that it improves outcomes.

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

The shared starting checkpoint has prior graph and reward training. The graph adjustment is zero for the rollout policy. All arms share 128 natural simulated runs, split evenly by hero. At 256 menus, four policy streams try each of 1,030 legal options for 4,120 continuations. The PPO denominator uses the actual sampling probabilities. Forced actions supply paired comparisons only. The objectives are clipped PPO with a KL penalty and a relative ranking loss on both graph-on and graph-off paths.

[JoyRM 17](spirejoy/joyrm/joy17.py) traces productive generation, discard triggers, installed resources and redraws after exhaust. A hit shares one damage budget across its observed paths. The model combines evidence from both final bosses with the outcome. Its sole terminal payout is $R=W(0.10+0.90J^2)$. The win-only update uses $R=W$. Human actions, card preferences, deck size, skip frequency, remaining health and agreement with the graph carry no reward.

## Evaluation

The matched arms use the same 1,000 fresh openings per hero. Additional weight and reward controls share a 128-opening subset per hero. Pulse measures a fixed proxy for a highlight win and has no training role. Neither the proxy nor graph alignment establishes human enjoyment.

| Hero | Current update | Wins / 1,000 | Highlights / wins | Highlights / starts | Mean winning deck |
|---|---|---:|---:|---:|---:|
| Ironclad | Win only | 829 | 251 / 829 (30.3%) | 25.1% | 33.99 |
| Ironclad | Joy, graph disabled at evaluation | 821 | 255 / 821 (31.1%) | 25.5% | 33.64 |
| Ironclad | Joy, graph weight 3.5 | 826 | 254 / 826 (30.8%) | 25.4% | 33.81 |
| Silent | Win only | 666 | 136 / 666 (20.4%) | 13.6% | 36.39 |
| Silent | Joy, graph disabled at evaluation | 655 | 141 / 655 (21.5%) | 14.1% | 36.24 |
| Silent | Joy, graph weight 3.5 | 663 | 153 / 663 (23.1%) | 15.3% | 36.20 |

The main policy had 407 highlight wins in 2,000 starts, or 27.3% of its 1,489 wins. The win-only update had 387 highlight wins. Both used graph weight 3.5. The difference in highlights per start was +1.00 percentage point (paired 95% interval −0.25 to +2.25). Silent accounted for 17 of the 20 additional highlights.

Switching the graph on changed at least one choice in 873 starts. At the first divergence, the new pick had a graph connection in 750 cases versus 651 with the graph off. Only 39 versus 37 had a directly observed transfer between the relevant original cards followed by effective damage or absorbed block in a final boss fight. This conservative audit misses some generated or indirect effects. The graph-on difference in highlights per start was +0.55 points (−0.85 to +1.95). The graph remains an offline experiment.

[Report and formulas](spirejoy/GRAPH15.md) · [Training](spirejoy/g15_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Training audit](spirejoy/results/graph15-training.json) · [Fixed menus](spirejoy/results/graph15-probe.json) · [Matched outcomes](spirejoy/results/graph15.json) · [Weight study](spirejoy/results/graph15-subset.json)
