# SpireJoy V9.13

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V913_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.13 ·  Public-state Transformer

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

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected score times win. Only the policy heads are needed at inference. The Build policy head scores all out-of-combat decisions, including route selection, purchases and upgrades. Its six tensors use a learning rate of 0.00096. All other tensors use 0.00003. All four updates retain the inherited Adam state.

## Objective

For each Act III boss, V9.13 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the strongest dimension within each encounter. Let $s_1$ and $s_2$ be the resulting scores. The terminal objective averages these two scores. A win with just one exceptional encounter no longer receives the same credit as two exceptional encounters. The primary observation window ends at turn eight. Attributable incremental damage and persistent setup are unavailable. Neither raw damage nor a historical highlight metric substitutes for them.

$$
M=\tfrac{1}{2}(s_1+s_2),\quad J=WM,\quad R_\alpha=(1-\alpha)W+\alpha J,\qquad
L=L_{\rm PPO}+0.5 L_{\rm value}-0.002H+\lambda_{\rm fork}L_{\rm fork}.
$$

Build estimates advantages with $\gamma=1$ and $\lambda_B=1$. Its value targets equal the final $W$ and $WM$ on the complete run. Combat keeps $\lambda_C=0.95$ and bootstraps at the next non-combat state. Both towers update together.

The policy uses $\alpha=0.8$ for both PPO and fork ranking. The two critics predict $W$ and $J$. Their squared errors and corresponding advantages use weights 0.2 and 0.8. For the ranking loss, option $i$ must outperform option $j$ on at least three of four matched continuations with a mean reward advantage of at least 0.10. This advantage must remain at least 0.10 when any one of the four paired repeats is removed. The rule uses only the original simulation sample. The ranking term uses only the legal logits of each menu. Let $z^0$ denote the original rollout logits and $z$ the current logits.

$$
\tilde z_i=(z_i-\bar z)\sqrt{\frac{1+\operatorname{Var}(z^0)}{1+\operatorname{Var}(z)}},\qquad
\ell_{ij}=\log(1+\exp(\tilde z_j-\tilde z_i)).
$$

The denominator participates in backpropagation so that shrinking all large margins together has less effect. Adding one keeps ties differentiable. This normalization applies only to ranking. Inference takes the highest raw legal logit. Pair losses are averaged within each menu and then across menus per character. The gradient coefficient is capped at 0.2 and scaled down to keep the ranking gradient norm at most the joint PPO objective gradient norm on shared parameters.

The sampler chooses one reward menu per eligible act. It starts with an identity-coverage schedule, then swaps menus to expose the same candidate under different levels of deck support within a character and act. Each swap preserves the number of legal options and the overall floor for previously untried identities. Support features are binned rates of cards associated with extra draws, discards, energy gains or exhausting other cards in historical simulator logs. These associations may include passive triggers and are used only for sampling. Each legal option receives four matched continuations. After each forced choice, the sampler softens large score gaps for subsequent autonomous card rewards. For legal logits $z$, define

$$
d_i=(\max_j z_j-z_i)/4,\qquad f(d)=
\begin{cases}
d & d\leq 2 \\
2+\log(1+d-2) & d>2.
\end{cases}
\qquad \pi_i=\operatorname{softmax}(-f(d))_i
$$

For these decisions, the PPO numerator evaluates this distribution on current scores and the denominator evaluates it on the original scores. The entropy term uses the current distribution. Other decisions and the entire unbranched trajectory retain the source temperature of one. Evaluation takes the highest-scoring option without exploration. The forced choice contributes only to ranking. Autonomous decisions train both towers, with equal weight for the two characters and for natural play and continuations.

All training signals come from simulated play. Card names carry no preference weights. Deck size, skips, remaining HP, community rates, personal ratings and audience reactions have no direct reward or selection role. A high automatic score does not establish that a person would enjoy or learn the strategy.

### Retaining autonomous card rewards

After a fork, all autonomous card reward screens contribute to PPO. The total loss weight of these screens stays fixed within each parent run. Each row receives weight proportional to $1/(B_m D_b)$, where $B_m$ counts continuations with Build decisions at menu $m$ and $D_b$ counts Build decisions on continuation $b$. The weights are rescaled to the original sampled mass for that parent. Advantage centering and scaling use the original draws. The forced action is excluded from PPO.

## Results

Two disjoint training batches, A and B, contain 32 natural runs, 91 fork menus, all 370 legal choices and 1,480 continuations. The joint model alternates A, B, A, B. Each update has weight 4,096. Batch A uses 11,005 rows including 7,179 autonomous card rewards. Batch B uses 10,433 rows including 6,548 autonomous card rewards. Both use the same frozen rollout policy. Advantages and targets are fixed within each batch. At the start of the fourth update, 2.47% of the sampling weight had a probability ratio outside [0.8, 1.2]. The weighted mean KL divergence from the behavior policy was 0.00251 nats.

Two disjoint validation panels contribute 48 paired starts each per character. Both have been used for diagnostics. The 1,000-start test split remains untouched. The primary automatic score is the two-encounter mean M. The evaluation also tracks peak $S=\max(s_1,s_2)$ for comparison. The historical fields S_win and J in the pooled evaluation refer to the peak and its win-weighted value. Use the [two-boss table](spirejoy/results/v913-boss.json) for M and WM. Human enjoyment and learning transfer remain unmeasured.

| Character | Policy | Community pick gap (pp) | Changed first choices vs V8-B | Wins | Cards per win | Skip rate | Mean M on wins | Mean WM per start | Peak S on wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | — | 78/96 | 33.96 | 21.4% | 0.426 | 0.346 | 0.522 |
| Ironclad | V9.13 | 13.53 | 32/1,044 | 86/96 | 33.69 | 21.7% | 0.425 | 0.381 | 0.595 |
| Silent | V8-B | 14.17 | — | 67/96 | 36.18 | 18.6% | 0.457 | 0.319 | 0.579 |
| Silent | V9.13 | 14.41 | 29/1,010 | 65/96 | 36.48 | 18.4% | 0.488 | 0.330 | 0.660 |

### Matched exploration control

The control uses ordinary temperature-four sampling on the same types of decisions. Both arms use the same initial weights, optimizer state, natural paths, fork menus and random streams. Later states can differ. Actions with untempered source probability below 0.1% accounted for 1,048 of 13,727 autonomous reward decisions, up from 642 of 13,682 in the control. Distinct cards taken across at least two parent runs rose from 78 to 79 for Ironclad and from 70 to 73 for Silent.

On the paired validation panels Ironclad won 7 more starts and Silent won 4 fewer than the control. Changes in WM per start were −0.015 and −0.014. Both paired bootstrap intervals include zero. The model changed 23 of 2,054 first choices on fixed reward menus. Only six switches replaced one card with another. Agreement with simulation rankings on disjoint historical starts fell from 35 to 34 of 54. The evidence supports wider sampling. It does not establish improved build selection.

At the rollout policy, the median ratio of local derivatives across those 1,048 rare samples was 43.9%. Each ratio compares the derivative of log choice probability with respect to the sampled score against a fixed exploration adjustment at identical probabilities. This describes local sensitivity. It does not measure the full policy gradient.

[All card counts](spirejoy/results/v913-pooled.csv) · [Paired intervals](spirejoy/results/v913-pooled.json) · [First panel](spirejoy/results/v913-paired.json) · [Second panel](spirejoy/results/v913-repeat.json) · [Fixed menus](spirejoy/results/v913-menus-v8.json) · [Matched control](spirejoy/results/v913-menus.json) · [Training](spirejoy/results/v913-training.json) · [Exploration coverage](spirejoy/results/v913-combined.csv) · [Sensitivity](spirejoy/results/v913-sensitivity.json) · [Rank agreement](spirejoy/results/v913-mean-transfer.json) · [Card ranking](spirejoy/results/v913-motion.json)

The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Simulation counts each card once per reward menu. Absolute pick-rate gaps are weighted by community offers over a common panel with at least 100 community offers and ten simulated offers per policy. It covers 98.1% of Ironclad and 98.3% of Silent community offers. Survival, route changes and upload selection affect comparisons. Community data are used for evaluation only.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
