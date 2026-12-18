# V9.32 · Weight comparisons involving the frozen policy's first choice

## Testable question

A deployed greedy policy can reorder several low-ranked options without changing its action. In [the control](V931_RESULTS.md), modifying the return changed nine first choices across 2,054 fixed reward menus. Is the Build ranking loss spending much of its effort distinguishing actions that are all below the chosen one?

## Training-only check

The [preflight](results/v932-focus.json) uses the same 91 training menus, 370 legal options and eight paired continuations per option as the control. The frozen logits come from the original rollout, before either fit. Of 569 comparisons with positive weight, 279 involve a highest-scoring option. In 126 of those comparisons the simulated return favors a lower-scoring challenger. The other 290 comparisons involve two alternatives below the top.

| Share | Control | Treatment |
|---|---:|---:|
| Weight on comparisons touching a top option | 51.78% | 75.89% |
| Weight on comparisons favoring a challenger over a top option | 20.07% | 30.81% |
| Absolute initial loss slope on comparisons touching a top option | 50.00% | 75.18% |

Each cell averages four fractions, one per character and batch. For a pair oriented toward $i$, its slope magnitude is $w_{ij}\sigma(z_j^0-z_i^0)$ at initialization. This describes the partial derivative with respect to the scaled gap. Parameter gradients also depend on the normalization Jacobian, the network and cancellation between pairs. None of these percentages are gameplay results.

## Single treatment

Use the same [connected-turn reward](V931_REWARD.md) and [continuous weights](V929_RANKING.md) as V9.31. For a menu, let $L$ contain **all** legal options tied for the highest frozen logit. Let $I_{ij}$ indicate that either endpoint is in $L$. Compute

$$
S=\sum w_{ij},\qquad T=\sum I_{ij}w_{ij},\qquad
w'_{ij}=\tfrac12w_{ij}+\tfrac12 S\frac{I_{ij}w_{ij}}{T}.
$$

Keep the original weights if $T=0$. Every positive pair keeps at least half its weight. Each menu retains exactly its original total weight. The paired simulations still determine the sign. A gain for an alternative and a gain for the incumbent receive the same multiplier. Skip has the same treatment as every other action. The algorithm reads only legal logits, pair indices and weights. No changes to sampling, features, action scores, reward, PPO, critic targets, update budget or evaluation. This could also reinforce existing preferences, so a change in first choice alone is insufficient evidence of improvement.

## Checks

Compare the fourth checkpoint with V9.31. Require identical actor initialization, optimizer source, reward grid hash, PPO targets, menu mass, pair counts and action coverage. Check the initial PPO loss components and verify that the rank loss actually changes. Measure ordering on leader comparisons, the fixed policy menus and the independent historical comparison set. Report paired wins, common and connected scores, repeated productive turns and battle duration on both validation panels. Inspect fully natural behavior after freezing. Community estimates and named cards have no role in training or promotion. Preserve the final test panel.

~~~bash
uv run --locked --with torch python -m pytest -q test_v931.py test_v932.py
uv run --locked python v932_focus.py
uv run --locked --with torch python -u v932_run.py
uv run --locked --with torch python v926_pairs.py --trial 32
uv run --locked --with torch python v928_audit.py --trial 32
uv run --locked --with torch python v928_after.py --trial 32
uv run --locked --with torch python v928_margins.py --trial 32
uv run --locked --with torch python v931_audit.py --trial 32
~~~
