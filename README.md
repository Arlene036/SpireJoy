# SpireJoy · Graph 18

SpireJoy trains a shared deck-building and combat policy for Ironclad and Silent at A10. A directed knowledge graph provides context for draft choices. A separate rule-based model scores each completed run.

The [joint model](spirejoy/g18_fit.py) tests whether an updated combat policy can produce better feedback for deck building. On 2,000 held-out starts it earned **384 rule-defined highlights in 1,518 wins (25.3%)**. The win-only control earned 408 highlights in 1,524 wins (26.8%). The target of over 70% remains unmet. Human enjoyment has yet to be measured on this policy.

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

The two-stage fit uses 128 autonomous A10 starts per stage, 64 per hero. In stage one, both towers train on natural decisions and voluntary actions after forks. Stage two retains the combat checkpoint, restores the parent build weights, and resets the learned graph adjustments. The graph prior has coefficient 3.5 during sampling and training.

The [collector](spirejoy/g18_collect.py) selects two menus per start. At each menu it tries every legal choice, including skip, on two paired streams of policy randomness. For the Joy model this yields 2,070 continuations across 1,035 legal options. Only the combat policy after each forced choice differs between the two Joy treatments. Both use identical natural PPO samples and the same build policy during collection. The win-only arm uses the same protocol with a win-trained combat checkpoint and the same graph enabled.

[JoyRM 17](spirejoy/joyrm/joy17.py) scores the completed run. It tracks productive generation, discard triggers, installed resources and redraws after exhaust. Each hit has a single effective damage budget. The Joy payout is $R=W(0.10+0.90J^2)$ and the control uses $R=W$. Training excludes human gameplay labels and bonuses for specific cards, graph agreement, deck size, skipping or remaining health.

Four full-batch Adam steps update the two towers together in stage two. The loss is clipped PPO on natural choices with per-module KL penalties plus $0.20 L_{on}+0.20 L_{off}$. Each ranking term compares relative logit changes from initialization, weighted by terminal return differences from the forks. Forced choices supply ranking targets only.

## Matched evaluation

Each row uses 1,000 greedy A10 starts. A highlight is a victory that meets a fixed, hero-specific 75th percentile threshold from the reference population. [Pulse](spirejoy/pulse_reward.py) runs outside training and shares some combat evidence with JoyRM.

| Hero | Group | Wins/1,000 | Highlights/wins | Highlights/starts | Mean winning deck |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ironclad | Win only | 826 | 30.4% (251/826) | 25.1% | 33.95 |
| Ironclad | Joy, parent combat labels | 816 | 28.7% (234/816) | 23.4% | 34.10 |
| Ironclad | Joy, updated combat labels | 824 | 27.1% (223/824) | 22.3% | 34.04 |
| Ironclad | Same Joy weights, graph off at inference | 825 | 27.3% (225/825) | 22.5% | 33.95 |
| Silent | Win only | 698 | 22.5% (157/698) | 15.7% | 36.33 |
| Silent | Joy, parent combat labels | 695 | 22.9% (159/695) | 15.9% | 36.26 |
| Silent | Joy, updated combat labels | 694 | 23.2% (161/694) | 16.1% | 36.21 |
| Silent | Same Joy weights, graph off at inference | 700 | 20.7% (145/700) | 14.5% | 36.22 |

The change in highlights per start against the win-only arm is **-1.20 [-2.90, +0.55] percentage points**. The effect of enabling the graph at inference is **+0.70 [-1.05, +2.45] points**. After inspecting 128 seeds per hero, we extended the graph-off test to the other 872. The estimate for these additional starts alone is +1.43 [-0.40, +3.27] points. Brackets show paired 95% bootstrap intervals over openings. Each policy was trained once.

## What drives disagreement

With identical model weights, turning the graph on changed at least one draft in [1,460 of 2,000 starts](spirejoy/results/graph18-ablation-pairs.json). Every first difference was between two cards. At the first changed menu, a selected card and a held card had a graph edge on 1,416 runs with the graph enabled and 655 without it. The final bosses in winning runs showed a resource transfer leading to a hit or absorbed block for those card names on 64 and 30 runs, respectively. This narrow event trace can miss indirect interactions.

On 941 fixed menus the full graph changed 59 choices. Doubling only the direct coefficient changed 94 relative to the same graph-off weights. Of 362 menus where the parent preferred a different mapped card, 215 had a gap too large for even the most favorable bounded correction at the original coefficient. The remaining gap also depends on the training loss.

On the same 362 disagreements, updating the base network moved the graph challenger's margin by −1.172 logits on average. The learned graph path added +1.173 and the fixed prior added +1.127. A scale of 1.182 fitted on pairs where the graph gave equal or less support to the challenger explained most of the mean widening in pairs where it gave more. Separate four-step fits with PPO alone or fork ranking alone both widened margins. These are fixed-menu tests, with no win-rate estimates for the loss ablations.

For each community comparison card chosen exactly once, the [playability audit](spirejoy/g18_cases.py) replays the two final bosses. Master Planner was drawn seven times and playable in seven turns but never used. [Testing every legal action class](spirejoy/g18_playtest.py) at its first opportunity in each fight yielded 22 wins in 22 continuations. Playing it first increased the terminal score on those two trajectories while the discard-cycle style score stayed at zero. This case illustrates the limits of whole-run credit assignment.

The two combat policies gave consistent but opposing rankings for 13 pairs across ten menus on the original two streams. Only one of those reversals survived a separate test of all legal options on eight fresh streams per policy, 640 additional continuations. This selection tests reproducibility of apparent reversals. It does not estimate the error rate over all menus.

## Reproduction

[Full report and commands](spirejoy/GRAPH18.md) · [Paired results](spirejoy/results/graph18.json) · [Graph removal](spirejoy/results/graph18-ablation.json) · [Policy decomposition](spirejoy/results/graph18-origin.json) · [Loss interventions](spirejoy/results/graph18-loss.json) · [Fresh-stream check](spirejoy/results/graph18-confirmation.json)

The repository contains the code and aggregate results. Reproduction requires the local simulator, parent models, graph mapping and stage-one data described in the report. The offline bundle includes three sets of weights, five configurations, the scorer and a menu inspector. The live advisor is unchanged.
