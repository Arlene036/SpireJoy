# SpireJoy V9.31

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V931_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v931_chain.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.31 ·  Public-state Transformer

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

Each source and partner instance pair counts once per turn. Let $n$ be the highest two-turn count and $s'$ the adjusted score. The [diminishing curve](spirejoy/v924_curve.py) gives the first interaction one eighth of the remaining score and halves each subsequent increment. Each Act III boss also has a [connected-play score](spirejoy/V931_REWARD.md). Count a turn once if a play enables a second play, that play enables a third and the third produces a hit after mitigation or block that gets used on the same turn. The three instances must be distinct. The links require a recorded transfer through extra draws, generated cards, spent energy or discard followed by automatic play. $N$ counts qualifying turns and $T$ counts all turns. The final score averages the two complete boss encounters.

$$
s'=s+(1-s)\frac{1-2^{-n}}{4},\qquad
C=\min(1,4N/\max(1,T)),\qquad
s_{\rm chain}=0.75s'+0.25C.
$$

$$
M=\frac{s_{{\rm chain},1}+s_{{\rm chain},2}}{2},\qquad
J=WM,\qquad R_\alpha=(1-\alpha)W+\alpha J.
$$

A high score can reflect several different sequences. It does not establish credit for a particular card. A passive effect, an earlier floor or a setup spanning turns can escape this measure. Short fights can reach the cap with one qualifying turn.

$$
L_{\rm joint}=L_{\rm PPO}+0.5 L_{\rm value}-0.002H.
$$

Build estimates advantages with $\gamma=1$ and $\lambda_B=1$. Its value targets equal the final $W$ and $WM$ on the complete run. Combat uses $\lambda_C=0.95$ within each continuous segment and bootstraps at the next non-combat state. Only the final uninterrupted segment can receive a direct terminal score change. Both towers update together.

The policy uses $\alpha=0.8$. The value loss is $0.2\,\mathrm{MSE}(V_W,W)+0.8\,\mathrm{MSE}(V_J,J)$ on Build states, with the corresponding bootstrapped targets in Combat. The clipped PPO term uses the same weights to combine advantages, then standardizes within character and tower. The ratio clip is [0.8, 1.2]. Entropy is normalized by the log of the legal action count, floored at two actions.

Build also learns from [paired differences in simulated returns](spirejoy/V929_RANKING.md). Each option has eight matched continuations. All outcomes contribute to the comparison, including differences in survival. PPO uses the first four continuations and the natural parent runs.

$$
d_k=R_{ik}-R_{jk},\qquad
g=\left|\frac{1}{8}\sum_{k=1}^8d_k\right|,\qquad
e^2=\frac{\operatorname{Var}_{\mathrm{sample}}(d)}{8}.
$$

Orient each pair toward the positive mean difference. For a menu of $K$ actions, attenuate noisy gaps and divide by the number of possible pairs. Ties have zero weight. Normalize weights within each character and give the characters equal weight.

$$
w_{ij}=\frac{g}{\binom K2}\frac{g^2}{g^2+e^2},\qquad
L_{\rm rank}=\frac12\sum_r\frac{\sum_{(i,j)\in r}w_{ij}\ell_{ij}}{\sum_{(i,j)\in r}w_{ij}}.
$$

Define $z^0$ as the reference logits and $z$ as the current logits. The pairwise logistic loss uses legal scores normalized to the rollout scale.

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

The [training archive](spirejoy/results/v931-repeats.json) contains 32 parent runs, 91 sampled reward menus and every legal option at those menus. The 370 options each received eight continuations. Both fits use the same initial policy, Adam state, 1,480 PPO continuations and four alternating updates. The matched control uses the full interaction-adjusted base score. The treatment reserves 25% of each boss score for productive connected turns. The [score audit](spirejoy/results/v931-weights.json) finds changes on 2,293 of 2,329 winning continuations, with 26 reversals across 569 comparisons.

The [common evaluation](spirejoy/results/v931-blend.json) uses a frozen maximum across dimensions plus the interaction curve. Both characters use 96 matched natural starts from two reused validation panels of 48. There is one training seed. The 1,000-start test remains untouched. Community gaps are offer-weighted absolute differences in pick rates on eligible shared cards.

| Character | Policy | Community gap (pp) | Wins | Cards per win | Skip rate | Common score per win | Common score per start |
|---|---|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | 78/96 | 33.96 | 21.44% | 0.469 | 0.381 |
| Ironclad | Matched control | 13.41 | 81/96 | 33.69 | 22.05% | 0.481 | 0.406 |
| Ironclad | V9.31 | 13.40 | 79/96 | 33.71 | 22.27% | 0.478 | 0.394 |
| Silent | V8-B | 14.17 | 67/96 | 36.18 | 18.65% | 0.558 | 0.389 |
| Silent | Matched control | 13.99 | 63/96 | 36.52 | 18.56% | 0.618 | 0.406 |
| Silent | V9.31 | 14.11 | 63/96 | 36.49 | 18.22% | 0.612 | 0.402 |

The paired differences per start were −0.0121 for Ironclad and −0.0041 for Silent, with 95% bootstrap intervals of [−0.0473, +0.0193] and [−0.0392, +0.0317]. On [the actual training scale](spirejoy/results/v931-chain.json), the scores per start were 0.372 → 0.359 and 0.366 → 0.361. First choices changed on 9 of 2,054 [fixed menus](spirejoy/results/v931-menus.json). No clear improvement was detected. The working baseline is unchanged.

On wins, productive chains appeared on 162 of 1,327 Ironclad boss turns and 191 of 1,281 Silent turns. The matched control had 174 of 1,347 and 192 of 1,257. At least two turns qualified in 46 of 158 Ironclad fights and 58 of 126 Silent fights. The [duration audit](spirejoy/results/v931-duration.json) records short fights and matched encounters separately.

The [post-freeze observer](spirejoy/results/v931-Silent-decks.json) and [per-card comparison](spirejoy/results/v931-Silent-windows.csv) cover all 96 natural Silent starts. Corrosive Wave entered one permanent deck through transformation, with 18 voluntary plays. It was selected on zero of 35 reward menus across 32 other runs. Its two [late-boss plays](spirejoy/results/v931-after.csv) had no further draw that turn, and neither participated in a [credited three-play path](spirejoy/results/v931-participation.csv). The event ledger does not cover earlier encounters in detail. Human enjoyment and transfer after instruction remain unmeasured.

[All card counts](spirejoy/results/v931-pooled.csv) · [Boss usage](spirejoy/results/v931-usage.csv) · [Paired rates](spirejoy/results/v931-pooled.json) · [Training summary](spirejoy/results/v931-training.json)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
