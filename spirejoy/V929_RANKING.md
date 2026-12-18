# V9.29 · Continuous evidence weights for paired outcomes

## Question

Only 100 of 370 explored options appeared in a ranking comparison after the eight-draw eligibility screen. Does weighting the measured return difference continuously help the learner use more of those observations?

## Single change

Replace the binary eligibility and equal-menu averaging in the ranking loss with continuous weights. Retain V9.28's eight paired action streams, all legal actions, PPO draws, optimizer state, four alternating updates, shared encoder, two towers, blended terminal reward, gradient mixing, diagnostics and inference. The extra four draws still supply ranking evidence only. No preference is attached to an action kind, character, identity, deck size, remaining health or a human record.

For a menu $m$ with $K_m$ legal options, consider each unordered pair exactly once. Write $d_k=R_{ik}-R_{jk}$ for the eight differences on matched draws and orient the pair so that the average $g$ is positive. Define $e^2$ as the sample variance of the eight differences divided by eight. Exact ties up to numerical tolerance $10^{-12}$ receive zero weight.

$$
w_{mij}=\frac{g}{\binom{K_m}{2}}\frac{g^2}{g^2+e^2},\qquad
L_{\rm rank}=\frac{1}{2}\sum_{r}
\frac{\sum_{m,i,j\in r} w_{mij}\log(1+\exp(\tilde z_j-\tilde z_i))}
{\sum_{m,i,j\in r}w_{mij}}.
$$

The first factor scales with the observed gap and divides by all possible pairs to avoid giving larger menus more weight by construction. The second attenuates noisy gaps. The final normalization balances the two characters in each update. Logits use the same spread adjustment as the control. This is a heuristic. Shared environment randomness, correlated forks and selection of parent states preclude interpreting the factor as a probability of correctness.

## Preflight on training data

[Coverage checks](results/v929-weights.json) verify the same outcome-grid hash as [the control](results/v928-repeats.json). One pair ties. All 63 formerly selected pairs retain positive mass. The effective menu count is $(\sum_m w_m)^2/\sum_m w_m^2$ within each character and batch, with $w_m$ the sum of that menu's weights. It describes concentration only. The number of distinct parent trajectories remains 32.

| Batch | Character | Hard menus | Weighted menus | Weighted options | Pairs | Effective menus | Largest menu share |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Ironclad | 10 | 23 | 96/96 | 154/154 | 13.15 | 19.6% |
| A | Silent | 7 | 22 | 90/90 | 139/140 | 10.49 | 20.0% |
| B | Ironclad | 11 | 24 | 96/96 | 144/144 | 14.98 | 12.9% |
| B | Silent | 12 | 22 | 88/88 | 132/132 | 14.09 | 12.3% |

This increases direct coverage but also admits less certain comparisons. A large nominal count alone is insufficient evidence of better decisions. Check the paired return metrics and the two panels separately, in addition to the common historical comparisons. All card usage and community comparisons remain post-freeze diagnostics.

## Reproduction

Prepare the [eight-draw control](V928_RANKING.md) first. The verification checks the SHA-256 fingerprint, parent and option coverage, ranking masses, initial PPO targets, and checkpoint lineage.

```bash
uv run --locked --with torch python -m pytest -q test_v929.py
uv run --locked python v929_weight.py
uv run --locked --with torch python -u v929_run.py
uv run --locked --with torch python v926_pairs.py --trial 29
uv run --locked --with torch python v928_audit.py --trial 29
```

The last command reports movement on two fixed reference label sets, the four- and eight-draw comparisons. These labels overlap the training states. The separate historical diagnostic uses disjoint starts.
