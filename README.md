# SpireJoy V9.5

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V95_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.5 ·  Public-state Transformer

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

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected score times win. Only the policy heads are needed at inference. The Build policy head scores all out-of-combat decisions, including route selection, purchases and upgrades. Its six tensors use a learning rate of 0.00096. All other tensors use 0.00003.

## Objective

For each Act III boss, V9.5 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the maximum across dimensions and encounters. The primary observation window ends at turn eight. Attributable incremental damage and persistent setup are unavailable. Neither raw damage nor a historical highlight metric substitutes for them.

$$
J=WS,\quad R_\alpha=(1-\alpha)W+\alpha J,\qquad
L=L_{\rm PPO}+0.5 L_{\rm value}-0.002H+\lambda_{\rm fork}L_{\rm fork}.
$$

Build estimates advantages with $\gamma=1$ and $\lambda_B=1$. Its value targets equal the final $W$ and $WS$ on the complete run. Combat keeps $\lambda_C=0.95$ and bootstraps at the next non-combat state. Both towers update together.

The policy uses $\alpha=0.8$ for both PPO and fork ranking. The two critics predict $W$ and $J$. Their squared errors and corresponding advantages use weights 0.2 and 0.8. For the ranking loss, option $i$ must outperform option $j$ on at least three of four matched continuations with a mean reward advantage of at least 0.10. This advantage must remain at least 0.10 when any one of the four paired repeats is removed. The rule uses only the original simulation sample. Each qualifying pair contributes $\log(1+\exp(z_j-z_i))$, averaged within menu and then across menus per character. The gradient coefficient is capped at 0.2 and scaled down to keep the ranking gradient norm at most the joint PPO objective gradient norm on shared parameters.

The sampler chooses one reward menu per eligible act. It starts with an identity-coverage schedule, then swaps menus to expose the same candidate under different levels of deck support within a character and act. Each swap preserves the number of legal options and the overall floor for previously untried identities. Support features are binned rates of cards associated with extra draws, discards, energy gains or exhausting other cards in historical simulator logs. These associations may include passive triggers and are used only for sampling. Each legal option receives four matched continuations. All subsequent choices, including purchases, removals and combat, follow the source policy. The forced choice contributes only to ranking. Autonomous decisions train both towers, with equal weight for the two characters and for natural play and continuations.

All training signals come from simulated play. Card names carry no preference weights. Deck size, skips, remaining HP, community rates, personal ratings and audience reactions have no direct reward or selection role. A high automatic score does not establish that a person would enjoy or learn the strategy.

## Results

This is one joint update on the v0.111.0 simulator. It uses 16 natural runs, 45 menus, 186 legal options, 744 continuations, 63 ordered pairs and 4,096 sampled PPO decisions. Greedy evaluation uses one executable and 48 paired starts per character. The held-out 1,000-start test split remains untouched. Human enjoyment and learning transfer have not been measured.

| Character | Policy | Community pick gap (pp) | Changed first choices vs V8-B | Wins | Cards per win | Skip rate | Mean S on wins | Mean WS per start |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 14.15 | — | 37/48 | 33.86 | 22.0% | 0.536 | 0.413 |
| Ironclad | V9.5 | 13.82 | 18/1,044 | 38/48 | 33.32 | 21.5% | 0.638 | 0.505 |
| Silent | V8-B | 14.75 | — | 35/48 | 36.71 | 18.4% | 0.548 | 0.399 |
| Silent | V9.5 | 15.08 | 15/1,010 | 35/48 | 36.71 | 16.5% | 0.594 | 0.433 |

### Additional paired starts

On 48 fresh starts per character, Ironclad won 41 games with either learning rate. The score difference on wins was +0.007 (paired 95% interval −0.070 to +0.088). Silent won 32 games versus 31 at the lower learning rate. Its score difference was +0.012 (−0.017 to +0.050). The larger Ironclad gain on the primary panel did not replicate reliably. [Independent runs](spirejoy/results/v95-repeat.json) · [Independent card counts](spirejoy/results/v95-repeat.csv)

### Sensitivity to the Build policy learning rate

The control uses 0.00003 for all parameters. Both policies start from the same weights and optimizer state. All tensors outside the Build policy head match exactly after the update. Relative to the control, only 5 of 1,044 fixed Ironclad choices and 0 of 1,010 fixed Silent choices changed. The ranking loss fell, but the ordering stayed the same on all 63 training comparisons and 65 comparisons from a separate historical sample.

In the 21 paired runs with divergent records, the first change was a card reward in 8 of 11 Ironclad runs and 3 of 10 Silent runs. Replaying only these cases with the two reward policies swapped shows that other decisions can change the outcome even when a fixed card panel shows no changes. These cases were selected for divergence and cannot estimate population effects.

[All card counts](spirejoy/results/v95-paired.csv) · [Fixed menus](spirejoy/results/v95-menus-v8.json) · [Step-size control](spirejoy/results/v95-menus.json) · [Weight check](spirejoy/results/v95-weights.json) · [Ranking check](spirejoy/results/v95-transfer.json) · [Policy swaps](spirejoy/results/v95-paths.json) · [Training statistics](spirejoy/results/v95-training.json) · [Paired outcomes](spirejoy/results/v95-paired.json)

The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Simulation counts each card once per reward menu. Absolute pick-rate gaps are weighted by community offers over a common panel with at least 100 community offers and ten simulated offers per policy. It covers 96.9% of Ironclad and 96.7% of Silent community offers. Survival, route changes and upload selection affect comparisons. Community data are used for evaluation only.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
