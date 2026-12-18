# V9.35 · Gradients through ranking normalization

This experiment changes a single derivative in the Build ranking loss. The [terminal reward](V934_REWARD.md), paired comparisons, PPO, combat training, optimizer initialization and evaluation schedule are held fixed. We compare with the [joint control](V934_RESULTS.md) starting from the same rollout policy. Neither checkpoint continues from the other.

## Why test this

With the new reward, 126 comparisons favored a challenger to the collection policy's first choice. The two latest fits both put only 2 challengers ahead. No training pair changed order between fits. One possible cause is a derivative that suppresses changes to a menu's overall scale. Another is that a large fraction of comparisons disagree across two groups of four continuations. This test addresses the derivative only.

## Treatment

Let $u$ be the legal action scores after [context centering](V933_CONTEXT.md). Let $z^0$ be the frozen rollout logits. Only the ranking loss uses the following transform.

$$
a=\sqrt{\frac{1+\operatorname{Var}(z^0)}{1+\operatorname{Var}(u)}},\qquad
\tilde z=(u-\bar u)\operatorname{stopgrad}(a).
$$

The forward values at a common model are identical. In the control the gradient also flows through $a$. For two options and a current score gap $d$, the control's local derivative of the scaled gap with respect to $d$ is $a/(1+d^2/4)$. The experimental derivative is $a$. This is a surrogate gradient. It can make global compression easier, even when the order stays the same. Both versions keep the gradient through action-kind centering and use the same norm cap on the rank contribution. Neither modifies inference logits.

## Check before training

The [source probe](v935_probe.py) differentiates each batch's weighted pair loss with respect to the stored logits at the collection policy. It keeps all contextual groups intact and performs no network update. For a challenger $i$ preferred by the simulations over the original first choice $j$, the score gap moves in the preferred direction if $\partial L/\partial z_j-\partial L/\partial z_i>0$ under a local negative gradient step.

| [Training-only diagnostic](results/v935-gradient-probe.json) | Live scale | Detached scale |
|---|---:|---:|
| Menus | 91 | 91 |
| Weighted rank loss summed across the two batches | 11.43619 | 11.43619 |
| Challengers with favorable local derivative | 106/126 | 124/126 |
| Menus with a local step toward smaller spread | 60/91 | 78/91 |
| Share of squared gradient parallel to centered scores | 0.82% | 45.23% |

The projection is computed separately per menu, then squared lengths are summed. These are derivatives in score space. Shared parameters, the other losses, clipping and Adam all affect the actual update. The last two rows show a substantial risk of losing confidence without improving a decision.

## Readout

Freeze the fourth update, then inspect the same 569 pairs for changes in both directions, the 126 challenges, untrained comparison menus, the distribution of score spreads, and first-choice changes on the same 2,054 menus. A lower rank loss alone is insufficient. Compare paired natural trajectories, survival, deck size, chain and return counts, same-duration fights and the common score. Keep the two 48-start panels per character as development data. The final test remains sealed. The human and community observations stay outside training and selection.

Run from the project directory after completing the control archive. The last audit also checks that the aggregate bonuses reproduce the recorded scores.

~~~bash
uv run --locked --with torch python -m pytest -q test_v935.py
uv run --locked --with torch python v935_probe.py
uv run --locked --with torch python -u v935_run.py
uv run --locked --with torch python v926_pairs.py --trial 35
uv run --locked --with torch python v928_audit.py --trial 35
uv run --locked --with torch python v928_after.py --trial 35
uv run --locked --with torch python v928_margins.py --trial 35
uv run --locked --with torch python v931_audit.py --trial 35
uv run --locked --with torch python v932_shift.py --trial 35
uv run --locked --with torch python v934_cap.py --trial 35
~~~
