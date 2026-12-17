# SpireJoy V9.14

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V914_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.14 ·  Public-state Transformer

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

For each Act III boss, V9.14 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the strongest dimension within each encounter. Let $s_1$ and $s_2$ be the resulting scores. The terminal objective averages these two scores. A win with just one exceptional encounter no longer receives the same credit as two exceptional encounters. The primary observation window ends at turn eight. Attributable incremental damage and persistent setup are unavailable. Neither raw damage nor a historical highlight metric substitutes for them.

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

Let $u^0_i=-f(d^0_i)$ be the original sampling logits. During optimization the exploration adjustment stays fixed for each recorded menu. For the autonomous card rewards after a fork, the PPO denominator uses the original probabilities and the numerator uses the following current probabilities.

$$
\pi_0=\operatorname{softmax}(u^0),\qquad
\pi_\theta=\operatorname{softmax}\left(u^0+(z_\theta-z^0)/4\right)
$$

Both distributions agree at the rollout scores. The local derivative of the sampled log probability with respect to its score is $(1-\pi_{\theta,i})/4$. The entropy term uses the current distribution. Other decisions and the entire unbranched trajectory retain the source temperature of one. Evaluation takes the highest-scoring option without exploration. The forced choice contributes only to ranking. Autonomous decisions train both towers, with equal weight for the two characters and for natural play and continuations.

All training signals come from simulated play. Card names carry no preference weights. Deck size, skips, remaining HP, community rates, personal ratings and audience reactions have no direct reward or selection role. A high automatic score does not establish that a person would enjoy or learn the strategy.

### Retaining autonomous card rewards

After a fork, all autonomous card reward screens contribute to PPO. The total loss weight of these screens stays fixed within each parent run. Each row receives weight proportional to $1/(B_m D_b)$, where $B_m$ counts continuations with Build decisions at menu $m$ and $D_b$ counts Build decisions on continuation $b$. The weights are rescaled to the original sampled mass for that parent. Advantage centering and scaling use the original draws. The forced action is excluded from PPO.

## Results

Two disjoint training batches, A and B, contain 32 natural runs, 91 fork menus, all 370 legal choices and 1,480 continuations. The joint model alternates A, B, A, B. Each update has weight 4,096. Batch A uses 11,005 rows including 7,179 autonomous card rewards. Batch B uses 10,433 rows including 6,548 autonomous card rewards. Both use the same frozen rollout policy. Advantages and targets are fixed within each batch. At the start of the fourth update, 2.58% of the sampling weight had a probability ratio outside [0.8, 1.2]. The weighted mean KL divergence from the behavior policy was 0.00281 nats.

Two disjoint validation panels contribute 48 paired starts each per character. Both have been used for diagnostics. The 1,000-start test split remains untouched. The primary automatic score is the two-encounter mean M. The evaluation also tracks peak $S=\max(s_1,s_2)$ for comparison. The historical fields S_win and J in the pooled evaluation refer to the peak and its win-weighted value. Use the [two-boss table](spirejoy/results/v914-boss.json) for M and WM. Human enjoyment and learning transfer remain unmeasured.

| Character | Policy | Community pick gap (pp) | Changed first choices vs V8-B | Wins | Cards per win | Skip rate | Mean M on wins | Mean WM per start | Peak S on wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | — | 78/96 | 33.96 | 21.4% | 0.426 | 0.346 | 0.522 |
| Ironclad | V9.14 | 13.52 | 32/1,044 | 83/96 | 33.65 | 21.9% | 0.427 | 0.369 | 0.600 |
| Silent | V8-B | 14.17 | — | 67/96 | 36.18 | 18.6% | 0.457 | 0.319 | 0.579 |
| Silent | V9.14 | 14.36 | 27/1,010 | 65/96 | 36.66 | 17.9% | 0.540 | 0.365 | 0.713 |

### Matched control

The comparison uses identical trajectories, initial weights, optimizer state and fork labels. The control recomputes the exploration adjustment on current scores. Silent won 65 of 96 starts in both arms. Its WM per start rose by 0.035 with a paired bootstrap 95% interval of [0.008, 0.070]. Ironclad won three fewer starts and its WM changed by −0.012 [−0.035, 0.009]. These exploratory intervals use one training seed and repeatedly inspected validation panels.

The first choice changed on four of 2,054 fixed reward menus. Three changes went from skipping to taking a card. Only one changed the preferred card. Both arms agreed with 34 of 54 comparisons from disjoint historical runs. The measured Silent improvement alone gives little evidence of a different drafting strategy.

### Frozen Build and Combat exports

Each exported policy includes its own copy of the shared encoder. A [paired crossover](spirejoy/results/v914-cross.json) replays all 96 starts per character with each combination of frozen exports. The two mixed arms add 384 simulations. No preferences, training updates or search are applied during evaluation.

| Build | Combat | Ironclad wins | Ironclad WM | Silent wins | Silent WM |
|---|---|---:|---:|---:|---:|
| Control | Control | 86/96 | 0.381 | 65/96 | 0.330 |
| Current | Control | 86/96 | 0.377 | 66/96 | 0.343 |
| Control | Current | 83/96 | 0.373 | 65/96 | 0.349 |
| Current | Current | 83/96 | 0.369 | 65/96 | 0.365 |

For Silent, changing only Combat increased WM on both panels with either Build export. The Build change increased WM on the second panel and slightly decreased it on the first. Both Build confidence intervals and one of the two Combat intervals include zero. Comparing the two full policies, Silent WM increased on 11 starts, decreased on four and tied on 81. The mean change stayed positive in every [leave-one-start-out check](spirejoy/results/v914-splits.json). Both panels are diagnostic. These results cannot identify individual card effects.

### Independent card-use audit

The [all-card audit](spirejoy/results/v914-usage.csv) reads completed greedy runs only. Each row distinguishes reward menus, distinct starts, copies in the final deck, automatic plays and manual plays. Only Act III boss events are available for combat. The audit separates cards visibly generated in that fight by instance ID. Absence of a generation event does not establish how the card was obtained. Multiple plays of the same instance on different turns count as a repeat within one encounter. No result from this audit is used for sampling, training or checkpoint selection.

| Silent card | Reward takes / offers | Starts with offers | Starts with card in final deck | Manual plays without recorded generation | Manual plays after generation |
|---|---:|---:|---:|---:|---:|
| Master Planner | 0/18 | 17 | 0 | 0 | 0 |
| Corrosive Wave | 0/36 | 33 | 1 | 2 | 0 |
| Grand Finale | 0/30 | 28 | 0 | 0 | 1 |

[All card counts](spirejoy/results/v914-pooled.csv) · [Paired intervals](spirejoy/results/v914-pooled.json) · [First panel](spirejoy/results/v914-paired.json) · [Second panel](spirejoy/results/v914-repeat.json) · [Fixed menus](spirejoy/results/v914-menus-v8.json) · [Matched control](spirejoy/results/v914-menus.json) · [Training](spirejoy/results/v914-training.json) · [Rank agreement](spirejoy/results/v914-mean-transfer.json) · [Card ranking](spirejoy/results/v914-motion.json)

The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Simulation counts each card once per reward menu. Absolute pick-rate gaps are weighted by community offers over a common panel with at least 100 community offers and ten simulated offers per policy. It covers 98.1% of Ironclad and 98.3% of Silent community offers. Survival, route changes and upload selection affect comparisons. Community data are used for evaluation only.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
