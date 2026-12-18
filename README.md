# SpireJoy V9.34

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V934_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v934_reuse.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.34 ·  Public-state Transformer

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

Each source and partner instance pair counts once per turn. Let $n$ be the highest two-turn count and $s'$ the adjusted score. The [diminishing curve](spirejoy/v924_curve.py) gives the first interaction one eighth of the remaining score and halves each subsequent increment. Each Act III boss also has a [connected-play score](spirejoy/V931_REWARD.md). Count a turn once if a play enables a second play, that play enables a third and the third produces a hit after mitigation or block that gets used on the same turn. The three instances must be distinct. The links require a recorded transfer through extra draws, generated cards, spent energy or discard followed by automatic play. Let $A$ contain those turns. The [redraw term](spirejoy/V934_REWARD.md) also tracks $D$, the turns when a card enables an extra draw of a different, previously productive instance and that instance contributes again. Both uses must lead to consumed block or a hit on their respective turns, possibly through other plays. A regular draw or a second copy does not qualify. $T$ counts all turns. The final score averages the two complete boss encounters.

$$
s'=s+(1-s)\frac{1-2^{-n}}{4},\qquad
C(X)=\min(1,4|X|/\max(1,T)),\qquad
s_{\rm reuse}=0.75s'+0.125C(A)+0.125C(A\cup D).
$$

$$
M=\frac{s_{{\rm reuse},1}+s_{{\rm reuse},2}}{2},\qquad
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

The higher average return determines the preferred action. For a menu with $K$ legal actions, downweight small or uncertain differences. Ties receive zero weight. Define $I_{ij}$ as one if the pair includes any option tied for the highest logit of the frozen rollout policy. Set $S=\sum w_{ij}$ and $T=\sum I_{ij}w_{ij}$ within the menu.

$$
w_{ij}=\frac{g}{\binom K2}\frac{g^2}{g^2+e^2},\qquad
w'_{ij}=\frac{w_{ij}}2+\frac{S I_{ij}w_{ij}}{2T}.
$$

Use the original weights if $T=0$. This [comparison rule](spirejoy/V932_FOCUS.md) preserves total weight per menu and increases emphasis on evidence directly involving the original first choice. It treats either direction equally. Each character carries half the total ranking weight.

$$
L_{\rm rank}=\frac12\sum_r\frac{\sum_{(i,j)\in r}w'_{ij}\ell_{ij}}{\sum_{(i,j)\in r}w'_{ij}}.
$$

In the [Build ranking loss](spirejoy/V933_CONTEXT.md) only, remove the average change in scores by action kind across menus. Within each update group menus by character and set of legal action kinds. For group $G$ with kinds $K$, $A_{mk}$ contains the options of kind $k$ on menu $m$. Each menu contributes one mean per kind. $z^0$ denotes the frozen source logits. The group means remain differentiable.

$$
b_k=\frac1{|G|}\sum_{m\in G}\frac1{|A_{mk}|}\sum_{i\in A_{mk}}(z_{mi}-z^0_{mi}),\qquad
u_{mi}=z_{mi}-b_{k(i)}+\frac1{|K|}\sum_{k\in K}b_k.
$$

Groups with fewer than two menus or kinds retain $u=z$. Within each menu the pairwise logistic loss uses legal scores normalized to the rollout scale.

$$
\tilde z_i=(u_i-\bar u)\sqrt{\frac{1+\operatorname{Var}(z^0)}{1+\operatorname{Var}(u)}},\qquad
\ell_{ij}=\log(1+\exp(\tilde z_j-\tilde z_i)).
$$

PPO and inference use the uncentered policy. Removing a shared shift from the ranking calculation still allows the final policy to change its general tendency to skip.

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

The [training archive](spirejoy/results/v934-repeats.json) covers 32 parents and 91 reward menus. All 370 legal options received eight matched continuations. Both fits use the same initial model and optimizer, the same 1,480 PPO continuations and four alternating updates. The matched control gives the entire 0.25 turn component to same-turn chains. Adding productive redraws changes [1,696 of 2,329 winning continuation scores](spirejoy/results/v934-weights.json) and reverses 12 of 569 pair labels.

The [common score](spirejoy/results/v934-blend.json) uses the strongest calibrated dimension plus the interaction curve. Both policies play the same two development panels with 48 starts each per character. The results cover one training seed. The separate 1,000-start test remains sealed. The community gap is the offer-weighted absolute pick-rate difference on eligible shared cards.

| Character | Policy | Community gap (pp) | Wins | Cards per win | Skip rate | Common score per win | Common score per start |
|---|---|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | 78/96 | 33.96 | 21.44% | 0.469 | 0.381 |
| Ironclad | Matched control | 13.53 | 78/96 | 33.64 | 21.91% | 0.491 | 0.399 |
| Ironclad | V9.34 | 13.45 | 79/96 | 33.65 | 21.99% | 0.485 | 0.399 |
| Silent | V8-B | 14.17 | 67/96 | 36.18 | 18.65% | 0.558 | 0.389 |
| Silent | Matched control | 13.98 | 66/96 | 36.24 | 18.72% | 0.583 | 0.401 |
| Silent | V9.34 | 14.09 | 65/96 | 36.51 | 18.85% | 0.600 | 0.406 |

Using the [training score times win](spirejoy/results/v934-reuse.json), the paired differences per start were +0.0026 for Ironclad and +0.0076 for Silent. The 95% bootstrap intervals were [−0.0122, +0.0202] and [−0.0200, +0.0360]. The working baseline remains in place. Human enjoyment and transfer after instruction remain unmeasured.

Only three [first choices](spirejoy/results/v934-menus.json) changed in 1,044 fixed Ironclad menus and none in 1,010 Silent menus. [Every training pair](spirejoy/results/v934-shift.json) retained the same order across the two policies. On starts won by both, the number of [discard-triggered plays](spirejoy/results/v934-paired-auto.json) held at 43 for Silent. Matching on starting state, boss position, identity and fight duration gave 206 productive redraw turns in 145 encounters for each Ironclad policy and 170 in 112 for each Silent policy. The [redraw audit](spirejoy/results/v934-redraw-audit.json) includes only victories. The [cap audit](spirejoy/results/v934-cap.json) measures how often removing one qualifying turn changes the score.

The frozen Silent [observer](spirejoy/results/v934-Silent-windows.csv) verified all 96 natural starts. Corrosive Wave entered one deck through transformation and was played voluntarily 17 times in that run. The model selected it on zero of 36 reward menus across 32 other runs. The two [late-boss plays](spirejoy/results/v934-after.csv) had no subsequent draw that turn. No named-card results determine training, evaluation starts or model selection.

[All card counts](spirejoy/results/v934-pooled.csv) · [Boss usage](spirejoy/results/v934-usage.csv) · [Paired rates](spirejoy/results/v934-pooled.json) · [Training summary](spirejoy/results/v934-training.json)

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
