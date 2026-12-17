# SpireJoy V9-3

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V9_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9-3 ·  Public-state Transformer

 BUILD    [Run] [Boss] [Deck A ×2] [Deck B+] [Relic] [Potion] [Map] ...
          [Offer A] [Offer B] [Offer C] [Skip]

 COMBAT   [Run] [Player] [Enemy 1] [Hand A] [Hand B] [Pile C] [Power] ...
          [Play A → Enemy 1] [Play B] [End turn]

                One token at a time, same embedding weights
        ┌─────────────────────────┐     ┌──────────────────────────────┐
        │ ID, category, section   │     │ 210 numeric + 48 prior slots │
        │ embedding lookup        │     │ symlog → 512 → SiLU → 256    │
        └───────────────┬─────────┘     └───────────┬──────────────────┘
                        └──────────── add ──────────┘
                                       │
                              [x₀] [x₁] ... [xₙ]
                               256 values each
                                       │
             ┌──── Shared Transformer block, repeated 3 times ────┐
             │  U = RMSNorm(X)                                   │
             │  Q = U Wq          K = U Wk          V = U Wv     │
             │  Y = X + SelfAttention(Q,K,V)       4 heads × 64  │
             │  Z = Y + SwiGLU(RMSNorm(Y))       256 → 704 → 256 │
             └─────────────────────────┬─────────────────────────┘
                                       │
                           Route by decision type
                   ┌───────────────────┴──────────────────┐
             BUILD TOWER                            COMBAT TOWER
          Block 4B → RMSNorm                     Block 4C → RMSNorm
              │        │                             │        │
          [options] [state]                      [options] [state]
              │        ├──────────┐                  │        ├──────────┐
         Policy B ◄────┤          │             Policy C ◄────┤          │
              │     V_W(B)     V_J(B)            │     V_W(C)     V_J(C)
           π_build      │          │              π_combat     │          │
         PPO + fork     └── MSE ───┘                PPO        └── MSE ───┘
           entropy                                 entropy
```

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected score times win. Only the policy heads are needed at inference.

## Objective

For each Act III boss, V9-3 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the maximum across dimensions and encounters. The primary observation window ends at turn eight. Attributable incremental damage and persistent setup are unavailable. Neither raw damage nor a historical highlight metric substitutes for them.

$$
J=WS,\quad R_\alpha=(1-\alpha)W+\alpha J,\qquad
L=L_{\rm PPO}+0.5 L_{\rm value}-0.002H+\lambda_{\rm fork}L_{\rm fork}.
$$

The main arm uses $\alpha=0.8$ for both PPO and fork ranking. A factorial control uses zero for either or both. One reached reward menu per act is sampled uniformly. Each legal action class gets four matched continuations with independent downstream decisions. Interventions train the ranking objective only. Autonomous decisions train both towers, with equal weight for the two characters and for natural play and suffixes.

All training signals come from simulated play. Card names carry no preference weights. Deck size, skips, remaining HP, community rates, personal ratings and audience reactions have no direct reward or selection role. A high automatic score does not establish that a person would enjoy or learn the strategy.

## Results

This is a single training replicate of V9-3 at the fixed fourth update. Each character uses the same 48 held-out A10 starts for both policies. Evaluation uses greedy actions. All 2,900 forced continuations are excluded. The reference is the frozen V8-B initialization. The larger factorial study remains paused.

| Character | Policy | Community pick gap (pp) | Changed first choices | Wins | Cards per win | Skip rate | Mean S on wins | Mean WS per start |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 14.14 | — | 37/48 | 33.86 | 22.0% | 0.536 | 0.413 |
| Ironclad | V9-3 | 13.91 | 8/1,044 | 40/48 | 33.48 | 21.2% | 0.602 | 0.501 |
| Silent | V8-B | 14.75 | — | 35/48 | 36.71 | 18.4% | 0.548 | 0.399 |
| Silent | V9-3 | 15.00 | 11/1,010 | 37/48 | 37.11 | 16.8% | 0.697 | 0.537 |

The change in first choices uses a separate panel of frozen public menus. Only 19 of 2,054 decisions changed. Median winning deck sizes stayed at 34 and 36. Effective extra draws per observed boss turn went from 0.813 to 0.941 for Ironclad and from 0.673 to 0.774 for Silent. On the 35 Ironclad and 33 Silent starts where both policies won, mean S increased by 0.059 and 0.120. Both paired 95% intervals for the change in win rate include zero. Human enjoyment and learning transfer remain unmeasured.

### Training coverage and limitations

Each update starts from eight natural runs per character. The four updates cover 180 sampled menus and 725 legal choices with four continuations each. The learner used 1,358,695 autonomous decisions for value chains and drew 16,384 rows for gradient updates. The frozen calibration panel had 320 independent starts and 504 boss encounters on wins. Each boss stratum had fewer than 100 observations, so normalization uses character-level percentiles.

Only 110 menus yielded any ranking signal. In a leave-one-repeat-out check restricted to pairs where both actions won every time, the preferred action's mean advantage on the withheld repeat was 0.051 for Ironclad and 0.019 for Silent. Both parent-clustered intervals include zero. Silent reached the score ceiling in 20 of 37 wins. These results leave open how much of the improved automatic score comes from combat, route changes or deck construction.

[Card counts](spirejoy/results/v9-paired.csv) · [Paired intervals](spirejoy/results/v9-paired.json) · [Action margins](spirejoy/results/v9-margins.csv) · [Intervention coverage](spirejoy/results/v9-exposure.csv) · [Repeatability](spirejoy/results/v9-stability.json)

Simulated offers count a card once per reward menu. The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. The reported gap weights the absolute difference in conditional pick rates by community offers, covering 97.3% of Ironclad and 96.7% of Silent offers. Survival, routes and upload selection affect these comparisons. Only evaluation consumes these aggregates.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
