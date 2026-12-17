# SpireJoy V9.8

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V98_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.8 ·  Public-state Transformer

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

For each Act III boss, V9.8 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the maximum across dimensions and encounters. The primary observation window ends at turn eight. Attributable incremental damage and persistent setup are unavailable. Neither raw damage nor a historical highlight metric substitutes for them.

$$
J=WS,\quad R_\alpha=(1-\alpha)W+\alpha J,\qquad
L=L_{\rm PPO}+0.5 L_{\rm value}-0.002H+\lambda_{\rm fork}L_{\rm fork}.
$$

Build estimates advantages with $\gamma=1$ and $\lambda_B=1$. Its value targets equal the final $W$ and $WS$ on the complete run. Combat keeps $\lambda_C=0.95$ and bootstraps at the next non-combat state. Both towers update together.

The policy uses $\alpha=0.8$ for both PPO and fork ranking. The two critics predict $W$ and $J$. Their squared errors and corresponding advantages use weights 0.2 and 0.8. For the ranking loss, option $i$ must outperform option $j$ on at least three of four matched continuations with a mean reward advantage of at least 0.10. This advantage must remain at least 0.10 when any one of the four paired repeats is removed. The rule uses only the original simulation sample. Each qualifying pair contributes $\log(1+\exp(z_j-z_i))$, averaged within menu and then across menus per character. The gradient coefficient is capped at 0.2 and scaled down to keep the ranking gradient norm at most the joint PPO objective gradient norm on shared parameters.

The sampler chooses one reward menu per eligible act. It starts with an identity-coverage schedule, then swaps menus to expose the same candidate under different levels of deck support within a character and act. Each swap preserves the number of legal options and the overall floor for previously untried identities. Support features are binned rates of cards associated with extra draws, discards, energy gains or exhausting other cards in historical simulator logs. These associations may include passive triggers and are used only for sampling. Each legal option receives four matched continuations. After the forced choice, autonomous card rewards use $\pi_T(a|s)=\mathrm{softmax}(z/4)_a$. Both sides of the PPO ratio use this distribution for those rows. Other decisions and the entire unbranched trajectory retain the source temperature of one. Evaluation takes the highest-scoring option without exploration. The forced choice contributes only to ranking. Autonomous decisions train both towers, with equal weight for the two characters and for natural play and continuations.

All training signals come from simulated play. Card names carry no preference weights. Deck size, skips, remaining HP, community rates, personal ratings and audience reactions have no direct reward or selection role. A high automatic score does not establish that a person would enjoy or learn the strategy.

### Retaining autonomous card rewards

After a fork, all autonomous card reward screens contribute to PPO. The total loss weight of these screens stays fixed within each parent run. Each row receives weight proportional to $1/(B_m D_b)$, where $B_m$ counts continuations with Build decisions at menu $m$ and $D_b$ counts Build decisions on continuation $b$. The weights are rescaled to the original sampled mass for that parent. Advantage centering and scaling use the original draws. The forced action is excluded from PPO.

## Results

Four joint PPO epochs use a single frozen batch. The original policies, advantages and critic targets remain fixed for importance weighting and regression. At the start of the fourth epoch, 3.08% of the sampling weight had a probability ratio outside [0.8, 1.2]. The weighted mean KL divergence from the behavior policy was 0.00390 nats.

The training batch contains 16 natural runs, 45 fork menus, all 186 legal choices, 744 continuations and 70 ordered comparisons. Each pass uses 10,930 decisions at total weight 4,096, including 7,128 autonomous card reward decisions after the forks. Reusing the batch adds no independent starts.

We pool two disjoint validation panels of 48 paired starts per character. Both have been used for diagnostics. The 1,000-start test split remains untouched. Mean S is a continuous combat proxy. Human enjoyment and learning transfer remain unmeasured.

| Character | Policy | Community pick gap (pp) | Changed first choices vs V8-B | Wins | Cards per win | Skip rate | Mean S on wins | Mean WS per start |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | — | 78/96 | 33.96 | 21.4% | 0.522 | 0.424 |
| Ironclad | V9.8 | 13.75 | 42/1,044 | 82/96 | 33.13 | 23.3% | 0.562 | 0.480 |
| Silent | V8-B | 14.17 | — | 67/96 | 36.18 | 18.6% | 0.579 | 0.404 |
| Silent | V9.8 | 13.72 | 37/1,010 | 70/96 | 35.73 | 19.1% | 0.556 | 0.405 |

### What changed on identical menus

Relative to the one-epoch control, the model changed 50 of 2,054 first choices. A single scale factor per character explained 88.5% and 89.6% of the squared changes in menu-centered logits. The model agreed with 46 of 70 training comparisons and 39 of 65 historical comparisons on disjoint starts. The latter count was unchanged from the control. These comparisons use simulated continuation outcomes and can be noisy. We found no reliable improvement in identifying when a rare option helps a particular deck.

The number of exploration choices can overstate the number of independent opportunities. In autonomous continuations, 14 of 89 offered Silent card identities and 9 of 80 Ironclad identities were selected under only one parent run. All five selections of Master Planner or Corrosive Wave came from one parent, floor and set of offers. The decks varied across branches.

[Independent opportunities by card](spirejoy/results/v98-support.csv) · [All card counts](spirejoy/results/v98-pooled.csv) · [Pooled results and paired intervals](spirejoy/results/v98-pooled.json) · [First panel](spirejoy/results/v98-paired.json) · [Second panel](spirejoy/results/v98-repeat.json) · [Fixed menus](spirejoy/results/v98-menus-v8.json) · [One-epoch comparison](spirejoy/results/v98-menus.json) · [Training](spirejoy/results/v98-training.json) · [Logit scale](spirejoy/results/v98-scale.json) · [Ranking transfer](spirejoy/results/v98-transfer.json) · [Advantage audit](spirejoy/results/v98-audit.json) · [Coverage by card](spirejoy/results/v98-coverage.csv)

The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Simulation counts each card once per reward menu. Absolute pick-rate gaps are weighted by community offers over a common panel with at least 100 community offers and ten simulated offers per policy. It covers 98.1% of Ironclad and 98.3% of Silent community offers. Survival, route changes and upload selection affect comparisons. Community data are used for evaluation only.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
