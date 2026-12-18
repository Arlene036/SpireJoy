# SpireJoy V9.27

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V927_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v927_blend.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.27 ·  Public-state Transformer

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

The Build policy also learns from 139 simulated option comparisons. For each eligible pair the first action wins at least three of four paired return comparisons and leads by at least 0.10 on average, including after omitting any one repeat. The loss averages over pairs within a menu, then menus within each character, then characters. It uses legal logits normalized to the rollout scale. Define $z^0$ as the reference logits and $z$ as the current logits.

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

The sampler chooses one reward menu per eligible act. It starts with an identity-coverage schedule, then swaps menus to expose the same candidate under different levels of deck support within a character and act. Each swap preserves the number of legal options and the overall floor for previously untried identities. Support features are binned rates of cards associated with extra draws, discards, energy gains or exhausting other cards in historical simulator logs. These associations may include passive triggers and are used only for sampling. Each legal option receives four matched continuations. After each forced choice, the sampler softens large score gaps for subsequent autonomous card rewards. For legal logits $z$, define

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

The [training archive](spirejoy/results/v927-relabel.json) covers 32 parent runs and 91 intervention menus. Each of the 370 legal options has four simulated continuations. Updates use batches A, B, A, B and a PPO weight of 4,096 each. The matched control takes the maximum of the three dimensions. It uses the same initialization, optimizer state, simulation data and ranking thresholds.

In 2,346 final boss combats from winning training continuations, the mixed base score reached its ceiling 18 times compared with 482 for the maximum. Of 219 encounters with interaction evidence and a saturated control base, 214 regained room for interaction credit. The two scoring rules retained 134 common ranking pairs with no direct reversals.

The [paired evaluation](spirejoy/results/v927-blend.json) rescored all three actors using the control scale for the table below. Each character has 96 natural starts in two panels of 48. Both panels have been used for diagnosis. The independent 1,000-start split remains untouched. Community gaps are offer-weighted absolute differences in pick rates on eligible shared cards.

| Character | Policy | Community gap (pp) | Wins | Cards per win | Skip rate | M per win | WM per start |
|---|---|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | 78/96 | 33.96 | 21.4% | 0.469 | 0.381 |
| Ironclad | Matched control | 13.50 | 80/96 | 33.81 | 21.6% | 0.498 | 0.415 |
| Ironclad | V9.27 | 13.59 | 80/96 | 33.76 | 21.6% | 0.486 | 0.405 |
| Silent | V8-B | 14.17 | 67/96 | 36.18 | 18.6% | 0.558 | 0.389 |
| Silent | Matched control | 14.33 | 65/96 | 36.62 | 18.6% | 0.622 | 0.421 |
| Silent | V9.27 | 14.43 | 64/96 | 36.70 | 18.4% | 0.609 | 0.406 |

Against the matched control, WM per start changed by −0.0101 for Ironclad and −0.0153 for Silent. The paired 95% bootstrap intervals were [−0.0386, +0.0176] and [−0.0568, +0.0277]. On the training scale the changes were −0.0087 and −0.0131. These comparisons describe variation over reused starts with one training seed. The experiment did not establish an improvement.

First choices changed on 14 of 2,054 [identical menus](spirejoy/results/v927-menus.json). Across [49 shared Silent wins](spirejoy/results/v927-panels.json) with the same observed reward menus, choices, final card names, upgrades and boss identities, the mean control-scale score changed by −0.0038. This retrospective subgroup leaves relics, potions and other state differences uncontrolled.

The [full-run audit](spirejoy/results/v927-Silent-decks.json) covers every natural Silent start. Corrosive Wave was chosen on 0 of 34 reward menus. One permanent copy came from a transformation. Two games had 18 manual plays in total. The transformed run included two plays of the same instance in one late boss fight, with no recorded subsequent draw in either turn. These observations do not demonstrate deliberate drafting or a draw combo. All named cards are post-freeze observations only. Human enjoyment and learning transfer remain unmeasured.

[All card counts](spirejoy/results/v927-pooled.csv) · [Boss usage](spirejoy/results/v927-usage.csv) · [Paired rates](spirejoy/results/v927-pooled.json) · [Training summary](spirejoy/results/v927-training.json)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
