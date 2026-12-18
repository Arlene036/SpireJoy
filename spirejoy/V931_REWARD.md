# V9.31 · Reward connected plays that reach a result

## Question

A burst of independent two-card interactions can yield a high score even if none of those plays enables a longer sequence. Can the policy learn to convert resources through several plays more regularly? This is a single reward ablation against the V9.29 all-outcome control. The separate shared-win experiment is excluded from the comparison.

## Evidence from the training archive

The [training audit](results/v931-profile.json) covers every matched continuation, with 32 natural parents counted separately. The following table combines the two groups of four draws. Only completed wins enter these encounter statistics. An encounter scores high when its control score reaches 0.75. This threshold is descriptive only.

| Character | Boss encounters on wins | High | High without a qualifying turn | High with fewer than two qualifying turns | Turns with a chain / all turns |
|---|---:|---:|---:|---:|---:|
| Ironclad | 2,522 | 535 | 90 | 262 | 2,286 / 21,702 |
| Silent | 2,136 | 553 | 55 | 185 | 3,147 / 23,868 |

Of 1,088 high-scoring encounters, 447 have fewer than two qualifying turns. A fast or powerful deck may legitimately win this way. This leaves room to test a separate measure of sustained connected play. Forks share states and randomness. These counts do not represent independent runs or human ratings.

## Single change

Use the existing [public event ledger](v9_score.py). On each turn look for a directed path $A\to B\to C$ between three distinct card instances. Both links must be recorded transfers. The final play must settle a hit after mitigation or produce block that is actually consumed during the turn. All three plays and settlement must occur on that same turn. The source edges can arise from extra draws, energy that is spent, generated cards or an observed discard followed by automatic play.

For example, one action draws a second card. That second play supplies the energy spent to play a third card. The third play produces block and an incoming attack consumes that block. This qualifies. Two parallel draws from a single play do not establish the two-step path. Multiple paths or hits on a single turn count once. Unresolved draws, passive status flashes and unused block cannot complete a path.

Let $N$ count qualifying turns, $T$ count observed turns in that fight and $s'$ be the [control score](V927_REWARD.md). For each of the two Act III bosses use

$$
C=\min\left(1,\frac{4N}{\max(1,T)}\right),\qquad
s_{\mathrm{chain}}=0.75s'+0.25C.
$$

The new component reaches its cap at one qualifying turn in four. Idle turns can only leave its value unchanged or decrease it. A short fight can reach the cap on one chain. Report repeated qualifying turns and duration separately. The mixing weight and cap are experimental design choices. The metric misses support outside the traced resource graph, including some persistent effects and setups spanning turns. The prior score still carries its original weight relative to the other control dimensions.

Average the two scores to obtain $M$. Both towers receive $R=0.2W+0.8WM$ through the unchanged joint training objective. Both critics retain their win and win-weighted targets. Build ranking uses the same [continuous weights](V929_RANKING.md) on eight paired outcomes, including losses. All 370 options are explored, with the same four draws used for PPO and the same four additional draws used only for ranking. No human feedback, community pick rates, card-specific preferences, deck size, skip or remaining health bonus is used.

## Verification and evaluation

The [preflight](results/v931-weights.json) compares the control and treatment on all 2,960 continuations, checks every outcome and verifies the four PPO streams against their ranking counterparts when fitting. Among 2,329 winning continuations, 2,293 have different scores. Both treatments have 569 non-tied pairs. Eleven Ironclad and fifteen Silent pairs reverse direction. The action counts, source policy, Adam state, two batches and four alternating updates are held fixed.

Evaluate the fourth checkpoint on two reused, matched diagnostic panels. Report the existing common score and the old blended score alongside the new score, raw chain coverage, repeated turns, duration and win rate. Watch for a drop in survival or improved scores driven solely by short encounters. Preserve the independent final test and the human assessment. The post-freeze observer never supplies a training label.

## Reproduction

Prepare the [V9.29 control](V929_RANKING.md) first. From this directory run

~~~bash
uv run --locked --with torch python -m pytest -q test_v931.py
uv run --locked python v931_profile.py
uv run --locked --with torch python -u v931_run.py
uv run --locked --with torch python v926_pairs.py --trial 31
uv run --locked --with torch python v928_audit.py --trial 31
uv run --locked --with torch python v928_after.py --trial 31
uv run --locked --with torch python v928_margins.py --trial 31
~~~

Use the curve and blend fields in the local blend.json for the existing evaluation scales. The separate chain.json reports the new reward and its components. The actual rows of rank-audit.json use the new rewards. The other two label sets stay on their earlier scale.
