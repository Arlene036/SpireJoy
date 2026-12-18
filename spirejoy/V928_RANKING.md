# V9.28 · More paired draws for simulated option ranking

## Question

Can additional paired action draws reduce sensitivity to lucky continuations without losing too many decisions from the ranking loss? The treatment changes the number of observations used to construct ranking labels from four to eight. It does not add new states or PPO examples.

## Preflight

[Training data audit](results/v928-repeats.json) on the two archived training batches, with V9.27 scoring throughout. Both four-draw panels use the same parent observations, legal actions, simulator environment randomness, policy weights and exploration law. Only the stochastic action streams change. In each menu every legal option has the same streams. A positive retest means the original preference still has a positive mean margin in the other panel. Reselection additionally requires the four-draw vote and robustness thresholds.

| Character | Original pairs | Positive | Tie | Reversed | Reselected | Original mean gap | Retest gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ironclad | 72 | 34 | 1 | 37 | 6 | 0.280 | −0.018 |
| Silent | 67 | 45 | 0 | 22 | 13 | 0.331 | 0.079 |

These are selected comparisons, clustered within only 32 parent games. The gap reduction includes selection bias. It does not quantify the causal effect of an action.

## Intervention

Use the same reward on all eight matched draws. Retain the original 75% vote rule and minimum leave-one-out advantage. For each ordered pair define $d_k=R_{ik}-R_{jk}$ and accept exactly when

$$
\sum_{k=1}^8 \mathbf 1[d_k>0] \ge 6,\qquad
\frac{\sum_k d_k-\max_k d_k}{7} \ge 0.10.
$$

Every legal option is eligible. No individual pair must pass either four-draw screen. The resulting training set has 63 comparisons (27 Ironclad and 36 Silent), including 44 retained and 19 new comparisons. Directly ranked menus fall from 55 to 40 of 91 and represented options from 182 to 100 of 370. Stricter selection can reduce coverage and increase the influence of surviving menus.

Both panels are training data for ranking. Neither is a holdout. The second panel adds 1,480 archived continuations for ranking only. PPO retains the original 32 parents and 1,480 continuations. Reuse the matched V9.27 initialization and optimizer with four joint updates in A, B, A, B order, unchanged advantage estimation and gradient mixing. Keep all human and community data out of training and selection.

## Verification

The [loader](v928_eight.py) checks actor and simulation hashes, fork identities, stream disjointness, action alignment and equality to the original PPO outcome grid. Each epoch stores the combined grid fingerprint, selector, draw count and training pair counts. The common four-draw transfer diagnostic continues to use V9.27 labels. The new training comparisons are in the per-epoch summaries. Evaluate both frozen actors on the same two diagnostic panels of 48 starts per character. Report both the full-fight curve metric and the blended metric, plus fixed-menu disagreement, natural wins and observed usage. Leave the final 1,000-start split sealed.

After preparing the archived four-draw extension with `v918_collect.py` and completing V9.27, use the following from this directory.

```bash
uv run --locked python -m pytest -q test_v928.py
uv run --locked python v928_eight.py
uv run --locked --with torch python -u v928_run.py
uv run --locked --with torch python v926_pairs.py --trial 28
```
