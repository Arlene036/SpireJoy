# V9.33 · Can the ranking loss distinguish contexts from a shared shift?

The [training comparison audit](results/v932-shift.json) covers the same 569 oriented pairs as the [leader-weighted fit](V932_FOCUS.md). A higher margin means the policy moved toward the higher simulated return. Only 12 of 150 comparisons moved toward taking a card when taking had the higher return. In the reverse direction, 107 of 128 moved toward skipping. Among 291 comparisons between cards, 148 moved toward the higher return. On the separate [fixed menu panel](results/v932-margins.json), 1,926 of 2,053 comparable margins moved toward skipping, even though just seven decisions switched to skip.

A general shift in the relative score of two action types can produce this pattern. It might also be a useful adaptation. This experiment asks what survives when the Build comparison loss cannot learn from an offset shared across contexts. PPO retains the full action space and full gradient.

## One treatment

Keep every positive comparison, its orientation and its weight from V9.32. Within one update, group the ranked menus by character and the **set** of represented action kinds. The grouping never reads card IDs. For menu $m$, option $i$ and kind $k$, let $z$ denote the current logits, $z^0$ the frozen source logits and $A_{mk}$ the legal indices of that kind. For a group $G$ with kind set $K$, define

$$
d_{mk}=\frac{1}{|A_{mk}|}\sum_{i\in A_{mk}}(z_{mi}-z^0_{mi}),\qquad
b_k=\frac{1}{|G|}\sum_{m\in G}d_{mk}.
$$

In the **ranking calculation only**, feed the following values into the unchanged per-menu spread normalization and pairwise loss.

$$
u_{mi}=z_{mi}-b_{k(i)}+\frac{1}{|K|}\sum_{k\in K} b_k.
$$

Each menu contributes one mean per kind regardless of the number of options. Groups with fewer than two menus or kinds keep their original calculation. The average is differentiable over the complete group, even when the forward passes use separate chunks. Padding is removed first. No changes are applied to the deployed policy, rollouts, PPO logits, critics, reward, action coverage, source optimizer or the number of updates.

At the reference policy the two losses have the same value. Uniform shifts by kind within a group now cancel in the ranking loss. The relative ordering among options of the same kind and the contrast between menus remain available. The ranking gradient changes even at initialization. General shifts can still occur through PPO, parameter sharing or differences in the evaluation distribution.

## Planned checks

Use the fourth checkpoint without choosing among intermediate models. Verify the same reward-grid fingerprint, same initial PPO targets, matched pair counts, weights and training batches. Compare both directions of mixed-kind simulated labels and comparisons within kind. Inspect paired win and realized-chain scores and compare held-out historical choices. A smaller shared shift alone would not establish a better policy. Keep human and community feedback and all named-card monitoring outside training and model selection.

After preparing the V9.32 control, run from this directory

~~~bash
uv run --locked --with torch python -m pytest -q test_v933.py
uv run --locked --with torch python -u v933_run.py
uv run --locked --with torch python v926_pairs.py --trial 33
uv run --locked --with torch python v928_audit.py --trial 33
uv run --locked --with torch python v928_margins.py --trial 33
uv run --locked --with torch python v928_after.py --trial 33
uv run --locked --with torch python v931_audit.py --trial 33
uv run --locked --with torch python v932_shift.py --trial 33
~~~
