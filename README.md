# SpireJoy V9.28

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V928_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v927_blend.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.28 ·  Public-state Transformer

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
        PPO + rank*     └── MSE ───┘                PPO        └── MSE ───┘
           entropy                                 entropy

 * Rank gradients update the shared encoder and the Build policy path.
```

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected score times win. Only the policy heads are needed at inference. The Build policy head scores all out-of-combat decisions, including route selection, purchases and upgrades. Its six tensors use a learning rate of 0.00096. All other tensors use 0.00003. All four updates retain the inherited Adam state.

## Objective

For each Act III boss let $x$ consist of early access, sustained extra draws and realized support links. The [base score](spirejoy/V927_REWARD.md) is $s=0.75\max(x)+0.25\operatorname{mean}(x)$. A single strong dimension still dominates, while improvements on the other dimensions can contribute. Each dimension uses a frozen median and 95th percentile. The [interaction tracer](spirejoy/v923_effect.py) checks whether a status established in an earlier completed play is activated alongside a productive second card. A flash alone earns no credit. Drawn cards and energy must lead to a settled action. Block must be consumed. An opposing status application requires productive resource use within the other play. The trace lacks unique status-source identifiers, so these are observed connections with uncertain causal attribution.

Each source and partner instance pair counts once per turn. Let $n$ be the highest two-turn count and $s'$ the adjusted score. The [diminishing curve](spirejoy/v924_curve.py) gives the first interaction one eighth of the remaining score and halves each subsequent increment. A fully saturated base score has no room for additional credit. The terminal reward uses the average over both entire encounters.

$$
s'=s+(1-s)\frac{1-2^{-n}}{4},\qquad
M=\frac{s'_1+s'_2}{2},\quad J=WM,\quad R_\alpha=(1-\alpha)W+\alpha J.
$$

$$
L_{\rm joint}=L_{\rm PPO}+0.5 L_{\rm value}-0.002H.
$$

Build estimates advantages with $\gamma=1$ and $\lambda_B=1$. Its value targets equal the final $W$ and $WM$ on the complete run. Combat uses $\lambda_C=0.95$ within each continuous segment and bootstraps at the next non-combat state. Only the final uninterrupted segment can receive a direct terminal score change. Both towers update together.

The policy uses $\alpha=0.8$. The value loss is $0.2\,\mathrm{MSE}(V_W,W)+0.8\,\mathrm{MSE}(V_J,J)$ on Build states, with the corresponding bootstrapped targets in Combat. The clipped PPO term uses the same weights to combine advantages, then standardizes within character and tower. The ratio clip is [0.8, 1.2]. Entropy is normalized by the log of the legal action count, floored at two actions.

The Build policy also learns from [63 simulated option comparisons](spirejoy/V928_RANKING.md). For each eligible pair the first action wins at least six of eight paired return comparisons and leads by at least 0.10 on average, including after omitting any one repeat. The loss averages over pairs within a menu, then menus within each character, then characters. It uses legal logits normalized to the rollout scale. Define $z^0$ as the reference logits and $z$ as the current logits.

$$
\tilde z_i=(z_i-\bar z)\sqrt{\frac{1+\operatorname{Var}(z^0)}{1+\operatorname{Var}(z)}},\qquad
\ell_{ij}=\log(1+\exp(\tilde z_j-\tilde z_i)).
$$

The joint update combines both towers. The ranking term backpropagates through the Build policy and the shared encoder. Its coefficient depends on gradient norms over the parameters that both losses update.

$$
g=g_{\rm joint}+cg_{\rm rank},\qquad
c=\min\left(0.2,\frac{\|g_{\rm joint}\|_{\rm overlap}}{\|g_{\rm rank}\|_{\rm overlap}+10^{-12}}\right).
$$

The combined gradient is clipped to a norm of 0.5 before the Adam step. Inference uses the raw legal scores.

The sampler chooses one reward menu per eligible act. It starts with an identity-coverage schedule, then swaps menus to expose the same candidate under different levels of deck support within a character and act. Each swap preserves the number of legal options and the overall floor for previously untried identities. Support features are binned rates of cards associated with extra draws, discards, energy gains or exhausting other cards in historical simulator logs. These associations may include passive triggers and are used only for sampling. Each legal option receives eight matched continuations for ranking. Only the first four supply PPO examples. Both groups share the same starting state and environment randomness. Action sampling uses different streams across the two groups. After each forced choice, the sampler softens large score gaps for subsequent autonomous card rewards. For legal logits $z$, define

$$
d_i=(\max_j z_j-z_i)/4,\qquad f(d)=
\begin{cases}
d & d\leq 2 \\
2+\log(1+d-2) & d>2.
\end{cases}
\qquad \pi_i=\operatorname{softmax}(-f(d))_i
$$

Let $u^0_i=-f(d^0_i)$ denote the sampling logits. On autonomous reward screens after a fork, the PPO numerator and entropy use an exploration adjustment fixed at collection time.

$$
\pi_0=\operatorname{softmax}(u^0),\qquad
\pi_\theta=\operatorname{softmax}\left(u^0+(z_\theta-z^0)/4\right).
$$

The two distributions agree at the original scores. Other decisions and the entire unbranched trajectory retain the source temperature of one. Evaluation takes the highest-scoring option without exploration. The forced choice contributes only to ranking. Autonomous decisions train both towers, with equal weight for the two characters and for natural play and continuations.

All training signals come from simulated play. Card names carry no preference weights. Deck size, skips, remaining HP, community rates, personal ratings and audience reactions have no direct reward or selection role. A high automatic score does not establish that a person would enjoy or learn the strategy.

### Retaining autonomous card rewards

After a fork, all autonomous card reward screens contribute to PPO. The total loss weight of these screens stays fixed within each parent run. Each row receives weight proportional to $1/(B_m D_b)$, where $B_m$ counts continuations with Build decisions at menu $m$ and $D_b$ counts Build decisions on continuation $b$. The weights are rescaled to the original sampled mass for that parent. Advantage centering and scaling use the original draws. The forced action is excluded from PPO.

## Results

The [training archive](spirejoy/results/v928-repeats.json) covers 32 parent runs and 91 intervention menus. All 370 legal options received eight paired continuations. The matched control uses four draws for its ranking labels. Both fits use the same 1,480 PPO continuations, 32 natural parents, actor and optimizer initialization, and reward. The four updates use batches A, B, A, B with a PPO weight of 4,096 each.

[Replaying both policies](spirejoy/results/v928-rank-audit.json) on the 63 retained comparisons yielded 38 agreements with the simulated preference for each actor. None switched direction. Direct ranking coverage fell from 55 to 40 menus and from 182 to 100 options. Only 20 retained comparisons were between actions that both won on all eight continuations.

The [paired evaluation](spirejoy/results/v928-blend.json) uses the common maximum-based score to compare policies in the table. The blended training score is reported separately. Each character has 96 natural starts across two diagnostic panels of 48. These panels have been reused. The independent 1,000-start split remains untouched. Community gaps are offer-weighted absolute differences in pick rates on eligible shared cards.

| Character | Policy | Community gap (pp) | Wins | Cards per win | Skip rate | M per win | WM per start |
|---|---|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | 78/96 | 33.96 | 21.4% | 0.469 | 0.381 |
| Ironclad | Matched control | 13.59 | 80/96 | 33.76 | 21.6% | 0.486 | 0.405 |
| Ironclad | V9.28 | 13.42 | 78/96 | 33.36 | 22.5% | 0.459 | 0.373 |
| Silent | V8-B | 14.17 | 67/96 | 36.18 | 18.6% | 0.558 | 0.389 |
| Silent | Matched control | 14.43 | 64/96 | 36.70 | 18.4% | 0.609 | 0.406 |
| Silent | V9.28 | 14.09 | 66/96 | 36.73 | 18.7% | 0.623 | 0.429 |

Against the matched control, WM per start changed by −0.0322 for Ironclad and +0.0225 for Silent. The paired 95% bootstrap intervals were [−0.0738, +0.0053] and [−0.0280, +0.0720]. The corresponding changes on the blended training scale were −0.0279 and +0.0185. Only one training seed was used. Among the [61 Silent starts both policies won](spirejoy/results/v928-panels.json), M fell by 0.0064. The gain came from starts where only one policy won. It did not replicate across both panels.

First choices changed on 31 of 2,054 [identical menus](spirejoy/results/v928-menus.json). On 1,980 of 2,053 eligible menus the [score of skipping relative to the best card](spirejoy/results/v928-margins.json) increased. The shift was strongest in Act I. Of the changes, 22 switched from a card to skipping and none switched the other way. This suggests a broad shift in drafting behavior. It does not establish that the policy recognizes a completed deck.

The [full-run audit](spirejoy/results/v928-Silent-decks.json) covers all 96 natural Silent starts. Corrosive Wave appeared on 34 reward menus, was never selected there, and entered one permanent deck through transformation. The final bosses included three manual plays across two runs. The [all-card event audit](spirejoy/results/v928-after.csv) found no later draw on the same turn after any of the three plays resolved. Individual card usage is recorded only after freezing each policy. The automatic score is a proxy. Human enjoyment and transfer after instruction remain unmeasured.

[All card counts](spirejoy/results/v928-pooled.csv) · [Boss usage](spirejoy/results/v928-usage.csv) · [Paired rates](spirejoy/results/v928-pooled.json) · [Training summary](spirejoy/results/v928-training.json)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
