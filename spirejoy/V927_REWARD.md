# V9.27 · Testing whether a maximum hides productive interactions

This experiment compares two ways to combine the same three measured combat outcomes. It uses the V9.24 control with Build GAE λ = 1 and Combat GAE λ = 0.95. The two policies start from the same source weights and Adam state. They train on exactly the same two batches, four updates, and paired branches. No evaluation trajectory or human record contributes to the labels.

## Scoring

For each Act III boss, let $x$ contain the calibrated early access, sustained extra draws and realized links in $[0,1]$. Define $m=\max_i x_i$ and $a=\frac{1}{3}\sum_i x_i$. In the control the base score is $m$. The treatment uses

$$
b = 0.75m+0.25a,\qquad s'= b + (1-b)\frac{1-2^{-n}}{4}.
$$

The 75/25 split is a fixed experimental choice. It keeps an isolated maximum worth five sixths of its original value before the interaction term. A lower positive channel can now add evidence while the highest dimension is unchanged. A single saturated dimension no longer eliminates the interaction term unless the others are also saturated. The formula never increases the total score for a fixed trace. Recovering room for the interaction term means its marginal contribution can become positive again. There is a risk of undervaluing a specialized build that excels in just one dimension.

The count $n$ retains the [existing definition](V923_REWARD.md), including productive use and per-turn deduplication. The earlier combats observed by the [separate diagnostic](V925_OBSERVATION.md) remain outside this comparison. The terminal reward is $0.2W+0.8W(s'_1+s'_2)/2$. Every option in the ranking grid and both PPO towers use the same terminal reward. The only intervention is the base aggregation rule. There are no card-specific parameters, labels or sampling changes.

## Preflight on frozen training continuations

[Relabeling](results/v927-relabel.json) verifies both control score sums and the original grid sizes and comparison counts. Counts below refer to two complete final boss combats per winning continuation. Multiple continuations share one parent. A lower channel counts only when it is positive and strictly below the maximum.

| Character | Winning continuations | Combats | Any lower positive channel | Full base, control → blend | Interactions previously blocked | With restored room |
|---|---:|---:|---:|---:|---:|---:|
| Ironclad | 633 | 1,266 | 575 | 213 → 4 | 95 | 93 |
| Silent | 540 | 1,080 | 384 | 269 → 14 | 124 | 121 |

There were 32 parents, 91 menus and four continuations for each of the 370 legal options. The number of ranking pairs fell from 145 to 139 under the unchanged margin filter. The two rules share 134 pairs, with zero direct reversals. This relabeling is a check of the reward definition. It supplies no evidence about post-training policy quality.

## Reproduction

After the matched curve evaluation, run the following from this directory.

```bash
uv run --locked --with torch python -m pytest -q test_v927.py
uv run --locked --with torch python -u v927_run.py
```

The [runner](v927_run.py) writes a frozen label audit before the fit and checks it again after training. The paired evaluation in `runs/v927/blend.json` records both the control and treatment scores on the same 96 natural starts per character. Use the control score for cross-policy comparison and the new score as a secondary diagnostic. Changes in the numeric scale affect the ranking margin and the share of total reward that comes from winning. Reports must keep those effects visible. The automatic metrics cannot measure human enjoyment or learning.
