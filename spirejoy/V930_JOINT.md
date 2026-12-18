# V9.30 · Isolate build quality on shared wins

## Motivation

A reward comparison can be dominated by a difference in survival. For every ranked pair in the [control](V929_RANKING.md), split its eight-draw mean gap into two terms. One sums differences on draws where both actions win. The other sums differences where only one wins. Divide both by eight. In 273 of 569 comparisons the second term is larger in absolute magnitude. These comparisons account for 62.95% of the rank weight, giving equal weight to each character within each of the two batches. This is a property of the ranking labels. It does not measure gradient size or the fraction of the policy trained to survive.

## Intervention

Change the reward difference used for the Build ranking objective only. Let $W_{ik}$ indicate that action $i$ wins continuation $k$. Let $M_{ik}$ be the average blended realization score over both final bosses on a win and zero otherwise.

$$
d_k=W_{ik}W_{jk}(R_{ik}-R_{jk})=0.8W_{ik}W_{jk}(M_{ik}-M_{jk}).
$$

A nonshared outcome contributes zero to the eight paired differences. Keep the denominator of eight, so a single shared win supplies less evidence than eight equivalent shared wins. Orient the pair by the sign of the mean and let $g$ denote the absolute mean. With $e^2$ the sample variance of the eight differences divided by eight and $K$ the legal menu size, use

$$
w=\frac{g}{\binom K2}\frac{g^2}{g^2+e^2}.
$$

A tied mean receives zero weight. Preserve character normalization, the logistic loss, gradient scaling, all 370 legal actions across 91 menus, eight matched draws and the same 1,480 PPO continuations. PPO and both value heads still use all outcomes, including losses. The training reward remains $R=0.2W+0.8WM$. The fourth update is the evaluation checkpoint. Card identities, human decisions, pick rates, ratings, skips, deck size and remaining health have no preference weights. The three observational card checks run only after freezing the policy.

## Training preflight

[Aggregate checks](results/v930-joint-wins.json) reproduce the control fingerprint, weights and coverage before computing the new comparisons. There are 32 distinct parents. Repeated continuations share environment randomness.

| Batch | Character | Legal actions with rank weight | Comparisons | Reversed vs control | Largest menu share |
|---|---|---:|---:|---:|---:|
| A | Ironclad | 95/96 | 149 | 30 | 9.2% |
| A | Silent | 85/90 | 120 | 27 | 13.3% |
| B | Ironclad | 95/96 | 141 | 38 | 10.5% |
| B | Silent | 87/88 | 121 | 39 | 11.7% |

All 91 menus contribute. Of 569 previously weighted pairs, 38 have no shared win, 397 keep their ordering and 134 reverse. Counted across the four equally weighted strata, 9.23% of the new mass rests on fewer than four shared wins. In 154 of 531 comparisons, accounting for 25.70% of the new mass, the preferred action wins fewer continuations. Conditioning on success may favor less reliable paths.

Check wins and unconditional score per start alongside the mean difference among shared wins. Report both 48-start panels and an audit of agreement between the first and second four streams. The evaluation panels are diagnostic and reused. Preserve the independent test split and all prior checkpoints.

## Reproduction

Prepare the [continuous-weight control](V929_RANKING.md) first. From this directory run

~~~bash
uv run --locked --with torch python -m pytest -q test_v930.py
uv run --locked python v930_joint.py
uv run --locked --with torch python -u v930_run.py
uv run --locked --with torch python v926_pairs.py --trial 30
uv run --locked --with torch python v928_audit.py --trial 30
uv run --locked --with torch python v928_after.py --trial 30
uv run --locked --with torch python v928_margins.py --trial 30
~~~
