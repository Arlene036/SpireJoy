# SpireJoy V9.21

SpireJoy jointly trains a deck-building policy and a combat policy for Ironclad and Silent on solo A10. The experiment asks whether a policy can distinguish winning paths by the interactions its deck actually delivers in late fights.

[Experiment report](spirejoy/V921_RESULTS.md) · [Reproduction](spirejoy/README.md) · [Design](spirejoy/V9_DESIGN.md) · [Telemetry](spirejoy/examples/v9.rs) · [Scoring](spirejoy/v9_score.py) · [Training](spirejoy/v9_train.py)

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         V9.21 ·  Public-state Transformer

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

For each Act III boss, V9.21 measures effective access in turns one and two, sustained extra draws and distinct realized support links. It scales each measurement between a frozen median and 95th percentile, then takes the strongest dimension within each encounter. Let $s_1$ and $s_2$ be the resulting scores. The terminal objective averages these two scores. This gives credit for performing well in both encounters. The primary observation window ends at turn eight. Attributable incremental damage and persistent setup are unavailable. Neither raw damage nor a historical highlight metric substitutes for them.

$$
M=\tfrac{1}{2}(s_1+s_2),\quad J=WM,\quad R_\alpha=(1-\alpha)W+\alpha J,\qquad
L_{\rm joint}=L_{\rm PPO}+0.5 L_{\rm value}-0.002H.
$$

Build estimates advantages with $\gamma=1$ and $\lambda_B=1$. Its value targets equal the final $W$ and $WM$ on the complete run. Combat keeps $\lambda_C=0.95$ and bootstraps at the next non-combat state. Both towers update together.

The policy uses $\alpha=0.8$. The value loss is $0.2\,\mathrm{MSE}(V_W,W)+0.8\,\mathrm{MSE}(V_J,J)$ on Build states, with the corresponding bootstrapped targets in Combat. The clipped PPO term uses the same weights to combine advantages, then standardizes within character and tower. The ratio clip is [0.8, 1.2]. Entropy is normalized by the log of the legal action count, floored at two actions.

The Build policy also learns from 263 simulated option comparisons. For each eligible pair the first action wins at least three of four paired return comparisons and leads by at least 0.10 on average, including after omitting any one repeat. The loss averages over pairs within a menu, then menus within each character, then characters. It uses legal logits normalized to the rollout scale. Define $z^0$ as the reference logits and $z$ as the current logits.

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

The model uses [four disjoint training batches](spirejoy/results/v921-blocks.json) in order, one joint update per batch. Each contains eight starts per character. Across 64 natural runs, the sampler selected 184 menus and continued all 743 legal choices four times each. These 2,972 continuations share prefixes. All batches use the same frozen rollout policy. Each update has weight 4,096. The 42,004 training rows include 26,591 autonomous reward choices after forks. At the start of update four, 2.46% of the sampling weight had a probability ratio outside [0.8, 1.2]. Weighted mean KL divergence from the behavior policy was 0.00311 nats.

Two disjoint validation panels contribute 48 paired starts each per character. Both have been used for diagnostics. The 1,000-start test split remains untouched. The primary automatic score is the two-encounter mean M. The evaluation also tracks peak $S=\max(s_1,s_2)$ for comparison. The historical fields S_win and J in the pooled evaluation refer to the peak and its win-weighted value. Use the [two-boss table](spirejoy/results/v921-boss.json) for M and WM. Human enjoyment and learning transfer remain unmeasured.

| Character | Policy | Community pick gap (pp) | Changed first choices vs V8-B | Wins | Cards per win | Skip rate | Mean M on wins | Mean WM per start | Peak S on wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | V8-B | 13.85 | — | 78/96 | 33.96 | 21.4% | 0.426 | 0.346 | 0.522 |
| Ironclad | V9.21 | 13.64 | 31/1,044 | 80/96 | 33.46 | 22.4% | 0.454 | 0.378 | 0.623 |
| Silent | V8-B | 14.17 | — | 67/96 | 36.18 | 18.6% | 0.457 | 0.319 | 0.579 |
| Silent | V9.21 | 14.08 | 29/1,010 | 67/96 | 36.60 | 18.3% | 0.482 | 0.337 | 0.639 |

### Matched control

The control trains on A, B, A, B. The trial resumes from the exact same second checkpoint and Adam state, then uses C and D. This holds the number of updates and total PPO weight constant. The new batches change the distribution of starts, comparisons and returns. This single training seed cannot isolate the effect of data volume from the particular batches drawn.

The control won 83/96 Ironclad and 65/96 Silent starts. The trial changed mean WM per start by +0.009 for Ironclad and −0.029 for Silent. Paired 95% bootstrap intervals were [−0.040, +0.054] and [−0.074, +0.013]. They describe variation across reused validation starts and omit training-seed uncertainty. Silent won two more runs but scored lower on the [63 starts won by both policies](spirejoy/results/v921-pairs.json). There is no reliable overall improvement.

On [identical menus](spirejoy/results/v921-menus.json), 22 of 2,054 first choices changed relative to the control. Ten switched cards and twelve switched to skipping. In 18 cases the control’s top two probabilities differed by less than five percentage points. The trial agreed with 148/263 [simulated comparisons](spirejoy/results/v921-transfer.json) across A through D. The control agreed with 149/263, including comparisons on C and D that it never trained on. Both agreed with 34/54 disjoint historical comparisons collected with a different rollout policy.

Of the 26,591 autonomous reward decisions after a fork, 2,121 sampled an action whose original probability was below 0.1%. Neither frozen policy placed any of these actions first on the same menu. They accounted for 0.47% of total PPO weight. The gradient contribution may differ from the sample weight. The audits for [A](spirejoy/results/v921-audit.json), [B](spirejoy/results/v921-B-audit.json), [C](spirejoy/results/v921-C-audit.json) and [D](spirejoy/results/v921-D-audit.json) include skips and separate exploration from deterministic play.

[All card offers](spirejoy/results/v921-pooled.csv) · [Observed use](spirejoy/results/v921-usage.csv) · [Paired estimates](spirejoy/results/v921-pooled.json) · [Training summary](spirejoy/results/v921-training.json)

The usage audit runs after training. Its reward counts come from natural runs with deterministic choices. Observed combat use covers the Act III bosses. It separates cards seen being generated in battle from other plays. An offer, a final deck entry and a combat play can refer to different copies. A separate [all-floor Silent audit](spirejoy/results/v921-Silent-decks.json) counts net deck additions between decisions and manual plays across 96 replayed starts. The preceding decision is the observation boundary. Automatic changes can occur between decisions, and manual plays can include temporary copies.

The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Simulation counts each card once per reward menu. Absolute pick-rate gaps are weighted by community offers over a common panel with at least 100 community offers and ten simulated offers per policy. It covers 98.1% of Ironclad and 98.3% of Silent community offers. Survival, route changes and upload selection affect comparisons. Community data are used for evaluation only.

### Frozen policy crossover

The [paired crossover](spirejoy/results/v921-cross.json) reuses the two intact policies and runs 384 extra games on the same 96 starts per character. Each swapped export includes the shared encoder used by that policy. The table shows wins and mean win-weighted score per start (WM).

| Build | Combat | Ironclad wins | Ironclad WM | Silent wins | Silent WM |
|---|---|---:|---:|---:|---:|
| Control | Control | 83 | 0.369 | 65 | 0.365 |
| Trial | Control | 81 | 0.359 | 69 | 0.356 |
| Control | Trial | 82 | 0.382 | 64 | 0.349 |
| Trial | Trial | 80 | 0.378 | 67 | 0.337 |

For Silent, swapping in the trial Build policy added three or four wins depending on the Combat policy. Swapping in the trial Combat policy cost one or two wins. Both swaps reduced mean WM for Silent. For Ironclad, the Combat swap increased WM while the Build swap decreased it. Every individual swap’s paired 95% interval for WM included zero. The Silent Combat effect reversed sign between the two validation panels. The crossover measures the effect of deploying each decision policy, including interactions with later game states.

### Status visibility

A [read-only audit](spirejoy/results/v921-effects.json) replaced nonzero status amounts with zero in archived events after turn zero. All 11,255 amounts across 294 Act III boss encounters from 147 paired-panel wins were tested. The raw scorer produced identical records in every encounter, both through turn eight and over the entire fight. This measures direct sensitivity to status amounts. Keeping downstream actions and damage fixed means the test cannot estimate the gameplay value of removing an effect. The event stream can show a later activation of the same status type, but lacks a unique identifier connecting that activation to its original source.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
