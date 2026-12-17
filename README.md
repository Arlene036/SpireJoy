# SpireJoy V9.3

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V93_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.3 ·  Public-state Transformer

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

For each Act III boss, V9.3 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the maximum across dimensions and encounters. The primary observation window ends at turn eight. Attributable incremental damage and persistent setup are unavailable. Neither raw damage nor a historical highlight metric substitutes for them.

$$
J=WS,\quad R_\alpha=(1-\alpha)W+\alpha J,\qquad
L=L_{\rm PPO}+0.5 L_{\rm value}-0.002H+\lambda_{\rm fork}L_{\rm fork}.
$$

The policy uses $\alpha=0.8$ for both PPO and fork ranking. The two critics predict $W$ and $J$. Their squared errors and corresponding advantages use weights 0.2 and 0.8. For the ranking loss, option $i$ must outperform option $j$ on at least three of four matched continuations with a mean reward advantage of at least 0.10. This advantage must remain at least 0.10 when any one of the four paired repeats is removed. The rule uses only the original simulation sample. Each qualifying pair contributes $\log(1+\exp(z_j-z_i))$, averaged within menu and then across menus per character. The gradient coefficient is capped at 0.2 and scaled down to keep the ranking gradient norm at most the joint PPO objective gradient norm on shared parameters.

The sampler chooses one reward menu per eligible act. It starts with an identity-coverage schedule, then swaps menus to expose the same candidate under different levels of deck support within a character and act. Each swap preserves the number of legal options and the overall floor for previously untried identities. Support features are binned rates of cards associated with extra draws, discards, energy gains or exhausting other cards in historical simulator logs. These associations may include passive triggers and are used only for sampling. Each legal option receives four matched continuations. All subsequent choices, including purchases, removals and combat, follow the source policy. The forced choice contributes only to ranking. Autonomous decisions train both towers, with equal weight for the two characters and for natural play and continuations.

All training signals come from simulated play. Card names carry no preference weights. Deck size, skips, remaining HP, community rates, personal ratings and audience reactions have no direct reward or selection role. A high automatic score does not establish that a person would enjoy or learn the strategy.

## Results

This is a single diagnostic checkpoint on the v0.111.0 simulator. The two roles share weights. Greedy evaluation uses the same 48 starts per character as the reference panel. The ID and context arms share an evaluator binary. The archived V8-B panel comes from an earlier build. The 1,000-start test split remains untouched. Human enjoyment and learning transfer have not been measured.

| Character | Policy | Community pick gap (pp) | Changed first choices vs V8-B | Wins | Cards per win | Skip rate | Mean S on wins | Mean WS per start |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 14.15 | — | 37/48 | 33.86 | 22.0% | 0.536 | 0.413 |
| Ironclad | V9.3 | 14.05 | 12/1,044 | 38/48 | 33.18 | 21.4% | 0.590 | 0.467 |
| Silent | V8-B | 14.75 | — | 35/48 | 36.71 | 18.4% | 0.548 | 0.399 |
| Silent | V9.3 | 15.09 | 14/1,010 | 36/48 | 36.69 | 16.9% | 0.630 | 0.473 |

V9.3 and V8-B disagree on 26 of 2,054 frozen first choices. The context sampler and its identity-coverage control agree on all 2,054. Effective extra draws per observed boss turn average 0.904 for Ironclad and 0.739 for Silent in the context arm. The score reaches its cap in 6 of 38 Ironclad wins and 15 of 36 Silent wins.

### Exploration and limitations

Each arm uses 16 natural trajectories, 45 menus, 186 legal options and 744 continuations. The context arm obtains 25 distinct character, act and candidate combinations with contrasting support, compared with 10 in the control. Only five of the 25 yield a qualifying ranking involving that candidate in both contexts. Only one gives a direct comparison with skipping in both contexts. Both comparisons point in the same direction. The experiment establishes broader sampling coverage. Learning a conditional preference remains unverified.

[All card counts](spirejoy/results/v93-paired.csv) · [Fixed menus](spirejoy/results/v93-menus-v8.json) · [Sampler control](spirejoy/results/v93-menus.json) · [Coverage audit](spirejoy/results/v93-contrast.json) · [Training statistics](spirejoy/results/v93-context.json) · [Paired outcomes](spirejoy/results/v93-paired.json)

The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Simulation counts each card once per reward menu. Absolute pick-rate gaps are weighted by community offers over a common panel with at least 100 community offers and ten simulated offers per policy. It covers 96.9% of Ironclad and 96.7% of Silent community offers. Survival, route changes and upload selection affect comparisons. Community data are used for evaluation only.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
