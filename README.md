# SpireJoy V9.2

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V92_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.2 ·  Public-state Transformer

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

For each Act III boss, V9.2 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the maximum across dimensions and encounters. The primary observation window ends at turn eight. Attributable incremental damage and persistent setup are unavailable. Neither raw damage nor a historical highlight metric substitutes for them.

$$
J=WS,\quad R_\alpha=(1-\alpha)W+\alpha J,\qquad
L=L_{\rm PPO}+0.5 L_{\rm value}-0.002H+\lambda_{\rm fork}L_{\rm fork}.
$$

The policy uses $\alpha=0.8$ for both PPO and fork ranking. The two critics predict $W$ and $J$. Their squared errors and corresponding advantages use weights 0.2 and 0.8. For the ranking loss, option $i$ must outperform option $j$ on at least three of four matched continuations with a mean reward advantage of at least 0.10. This advantage must remain at least 0.10 when any one of the four paired repeats is removed. The rule uses only the original simulation sample. Each qualifying pair contributes $\log(1+\exp(z_j-z_i))$, averaged within menu and then across menus per character. The gradient coefficient is capped at 0.2 and scaled down to keep the ranking gradient norm at most the joint PPO objective gradient norm on shared parameters.

One reward menu per reached act with available offers is chosen for branching. The sampler prioritizes menus containing the most previously untried card identities for that character. It breaks ties using inverse visit counts and a seeded shuffle. A card's identity only indexes its counts in this sampler. Each legal option receives four matched continuations. All subsequent choices, including purchases, removals and combat, follow the source policy. The forced choice contributes only to ranking. Autonomous decisions train both towers, with equal weight for the two characters and for natural play and continuations.

All training signals come from simulated play. Card names carry no preference weights. Deck size, skips, remaining HP, community rates, personal ratings and audience reactions have no direct reward or selection role. A high automatic score does not establish that a person would enjoy or learn the strategy.

## Results

This is a single diagnostic checkpoint on the v0.111.0 simulator. The two roles share weights. Greedy evaluation uses the same 48 starts per character as the reference panel. The 1,000-start test split remains untouched. Human enjoyment and learning transfer have not been measured.

| Character | Policy | Community pick gap (pp) | Changed first choices vs V8-B | Wins | Cards per win | Skip rate | Mean S on wins | Mean WS per start |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 14.15 | — | 37/48 | 33.86 | 22.0% | 0.536 | 0.413 |
| Ironclad | V9.2 | 14.16 | 12/1,044 | 37/48 | 33.27 | 21.1% | 0.590 | 0.455 |
| Silent | V8-B | 14.73 | — | 35/48 | 36.71 | 18.4% | 0.548 | 0.399 |
| Silent | V9.2 | 14.90 | 15/1,010 | 37/48 | 36.54 | 17.0% | 0.630 | 0.486 |

The fixed-menu panel holds public context and legal candidates constant. Only 27 of 2,054 first choices differ from the reference. Effective extra draws per observed boss turn average 0.931 for Ironclad and 0.733 for Silent. The automatic score saturates on 7 of 37 Ironclad wins and 16 of 37 Silent wins. A high score can coexist with an unused or removed card. No deployment change is recommended from this diagnostic.

### Exploration and limitations

On 16 natural trajectories the equal-budget schedule covered 26 of 34 previously untried character-card pairs available in the batch. Replaying uniform menu selection on the same offers would cover four. The training grid has 44 menus, 176 legal actions and 704 continuations. An additional five diagnostic menus cover the other eight pairs. The ranking objective used 65 pairs from 26 menus. Twelve presampled training menus also received four fresh continuations per option using new policy randomness with the same game state. Neither diagnostic contributes gradients. Of 20 retained pairs in this subset, 16 had the same mean direction and 12 passed the original vote and effect thresholds again. These repeats share initial conditions and cannot establish how the policy performs across unrelated starts.

[All card counts](spirejoy/results/v92-paired.csv) · [Fixed menus](spirejoy/results/v92-menus-v8.json) · [Action margins](spirejoy/results/v92-margins.csv) · [Ranking stability](spirejoy/results/v92-rank.json) · [Training statistics](spirejoy/results/v92-training.json) · [Paired outcomes](spirejoy/results/v92-paired.json)

The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Simulation counts each card once per reward menu. Absolute pick-rate gaps are weighted by community offers over a common panel with at least 100 community offers and ten simulated offers per policy. It covers 96.9% of Ironclad and 97.5% of Silent community offers. Survival, route changes and upload selection affect comparisons. Community data are used for evaluation only.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
