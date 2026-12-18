# SpireJoy V9.22

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V922_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.22 ·  Public-state Transformer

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

For each Act III boss, V9.22 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the strongest dimension within each encounter. Let $s_1$ and $s_2$ be the resulting scores. The terminal objective averages these two scores. This gives credit for performing well in both encounters. Training uses the complete two encounters. The evaluation reports both the full fight and the first eight turns on every policy. The score follows resource transfers to observed outcomes. Persistent effects without a transfer remain uncredited.

$$
M=\tfrac{1}{2}(s_1+s_2),\quad J=WM,\quad R_\alpha=(1-\alpha)W+\alpha J,\qquad
L_{\rm joint}=L_{\rm PPO}+0.5 L_{\rm value}-0.002H.
$$

Build estimates advantages with $\gamma=1$ and $\lambda_B=1$. Its value targets equal the final $W$ and $WM$ on the complete run. Combat keeps $\lambda_C=0.95$ and bootstraps at the next non-combat state. Both towers update together.

The policy uses $\alpha=0.8$. The value loss is $0.2\,\mathrm{MSE}(V_W,W)+0.8\,\mathrm{MSE}(V_J,J)$ on Build states, with the corresponding bootstrapped targets in Combat. The clipped PPO term uses the same weights to combine advantages, then standardizes within character and tower. The ratio clip is [0.8, 1.2]. Entropy is normalized by the log of the legal action count, floored at two actions.

The Build policy also learns from 142 simulated option comparisons. For each eligible pair the first action wins at least three of four paired return comparisons and leads by at least 0.10 on average, including after omitting any one repeat. The loss averages over pairs within a menu, then menus within each character, then characters. It uses legal logits normalized to the rollout scale. Define $z^0$ as the reference logits and $z$ as the current logits.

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

The [two training batches](spirejoy/results/v922-windows.json) contain 32 natural starts and 91 intervention menus. Each of 370 legal options was followed by four simulated continuations. Four joint updates reuse A, B, A, B with a PPO weight of 4,096 per update. The matched control uses the same starts, continuations, initial weights and optimizer. Its training labels stop at turn eight. This trial follows the same resource transfers through the last turn of each fight. Both versions use the same frozen calibration and the same early access window.

Each character has two panels of 48 paired starts. The panels have been used repeatedly for diagnostics. The 1,000-start test split remains untouched. M is the two-boss mean, scored over each entire fight for every policy in this table. Community gaps use offer-weighted absolute differences in pick rates on eligible shared cards. The [card counts](spirejoy/results/v922-pooled.csv) report all denominators.

| Character | Policy | Community gap (pp) | Wins | Cards per win | Skip rate | M per win | WM per start |
|---|---|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | 78/96 | 33.96 | 21.4% | 0.440 | 0.358 |
| Ironclad | Matched control | 13.52 | 83/96 | 33.65 | 21.9% | 0.456 | 0.394 |
| Ironclad | V9.22 | 13.50 | 82/96 | 33.76 | 21.8% | 0.497 | 0.424 |
| Silent | V8-B | 14.17 | 67/96 | 36.18 | 18.6% | 0.482 | 0.337 |
| Silent | Matched control | 14.36 | 65/96 | 36.66 | 17.9% | 0.593 | 0.401 |
| Silent | V9.22 | 14.26 | 66/96 | 36.68 | 18.0% | 0.576 | 0.396 |

The paired change in WM per start was +0.030 for Ironclad and −0.005 for Silent. Their 95% bootstrap intervals were [−0.012, +0.074] and [−0.048, +0.033]. These describe variation across reused starts for one training seed. Ten of 2,054 [identical menus](spirejoy/results/v922-menus.json) changed first choice against the control. The data do not establish a consistent gain in building or human enjoyment.

The [reward pick table](spirejoy/results/v922-pooled.csv) counts deterministic reward choices. A card can enter the deck through a transformation or appear only in combat. The [Silent replay audit](spirejoy/results/v922-Silent-decks.json) distinguishes these observations from reward picks across all 96 runs. The [boss usage table](spirejoy/results/v922-usage.csv) counts plays only during the last two encounters. One transformed card was played 17 times across a winning run, twice in the final encounters and never selected from a reward. Repeated play by itself cannot establish a successful interaction.

[Full fight and eight-turn comparison](spirejoy/results/v922-windows.json) · [Eight-turn mean](spirejoy/results/v922-boss.json) · [Training summary](spirejoy/results/v922-training.json) · [Pick and win estimates](spirejoy/results/v922-pooled.json)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
