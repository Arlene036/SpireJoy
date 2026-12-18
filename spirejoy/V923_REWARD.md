# Crediting persistent effects in joint training

A setup paid for now can help later actions. A scorer that only follows cards, energy and block directly between plays can lose this connection. The [interaction tracer](v923_effect.py) adds a bounded contribution to the full-fight score of **each** Act III boss. The two-boss mean replaces the terminal target for both towers and every legal branch in the ranking grid. An unsuccessful run still returns zero.

## Evidence

1. Observe a positive status received by the player in a completed play. Exclude prior sightings, competing attributions, repeated grants, opposing owners, and grants directly following another flash or potion.
2. Find a later flash of the same type, immediately followed by a compatible outcome in the same turn and play scope. A distinct card instance must participate.
3. For a hit, check for positive settled damage to a monster within a player play. For block, check actual consumption. For extra draws, generated cards and energy, trace the resource to a play that reached an actual hit or absorbed block. A resource supplied outside a play needs a distinct, observed consumer. Passive hits and unspent resources do not qualify.
4. For an opposing status application, require that the other play also supplied a traceable resource that reached a settled outcome. This is evidence of co-activation. The archive lacks the original source identifier on a flash and the individual monster identifier on a status application. No incremental status damage can be inferred.
5. Count a source and partner instance pair once per turn even if an action produces many hits or flashes. Let $n$ be the largest combined count in any two adjacent turns. Additional idle turns have no value.

The code compares opaque status types for equality. It does not consult card names, hand-coded preferences, community rates, human decisions, ratings or the amount of a positive damage or status stack as a bonus. A card in the deck, a repeated manual play, or a flash without a verified follow-up earns nothing by itself.

## Matched ablation

With full-fight score $s$, the hard-cap version uses

$$
s'=s+(1-s)\frac{\min(n,2)}{8},\qquad
J=W\frac{s'_1+s'_2}{2},\qquad R=0.2W+0.8J.
$$

The remaining score factor bounds the contribution to at most a quarter of the unused score. It cannot distinguish interactions when the base score is already one. The policy, both value heads and ranking retain their loss definitions. The trainer restores the same original weights and Adam state for each arm and checks A, B, A, B checkpoints against the full-fight control.

Run from the project directory with the full-fight control available. The sensitivity audit also uses the two original sealed reserve batches C and D, which do not enter this fit.

```bash
uv run --locked --with torch python v923_audit.py
uv run --locked --with torch python -u v923_run.py
```

The sensitivity check censors the status amounts and the flash types separately on fixed logs. It tests dependence on those fields. It does not re-simulate altered gameplay. The post-fit comparison evaluates both scoring rules on each policy's same natural starts. The score is an automatic proxy. Human enjoyment and transfer require separate evaluation.

## Frozen training data

The [matched relabeling audit](results/v923-relabel.json) checks the saved parent returns and the comparison count at all four checkpoints. The score increased in 289 of 633 winning Ironclad suffixes and 309 of 540 winning Silent suffixes. The number of eligible comparison pairs changed from 142 to 144. There were 131 shared orientations and no direct reversals. These are correlated branches from 32 unbranched starts.

In the [sensitivity audit](results/v923-sensitivity.json), 1,139 of 2,346 boss encounters from winning training suffixes contained qualifying evidence. Removing either signal independently eliminated the extra credit on each of the 1,139. In 265 encounters the observed two-turn peak exceeded the cap. In 214 of those the original encounter score had room to increase. The same limitation appeared in 308 of 2,112 encounters in the two reserve batches, including 249 with remaining room.

The exposure counts are strongly imbalanced. Generated-card consumption dominates Silent. The opposing-status channel paired with verified resource consumption occurred zero times among winning continuations in A through D. A synthetic test exercises it. The training sample cannot show that this particular interaction was learned.

## Diminishing returns control

To test the ceiling effect, [the curve treatment](v924_curve.py) keeps the same two-turn count, first increment and maximum possible increment. It replaces the hard cap with

$$
s'=s+(1-s)\frac{1-2^{-n}}{4}.
$$

Each additional distinct interaction contributes half the preceding increment. The second interaction now earns less, and interactions beyond two can change the score. At $s=1$ the original saturation remains. The [relabeling table](results/v924-relabel.json) shows how often the new curve changes the same simulated outcomes. The hard cap produces 144 stable comparisons and the diminishing curve produces 145. They share 142 pairs with no reversals.

Run `uv run --locked --with torch python -u v924_run.py` from this directory after the hard-cap arm has trained. The two experiments use independent directories. Before evaluating, the curve runner acquires a shared lock on the earlier fit and checks all evaluation markers. The checkpoint comparison covers the source, optimizer lineage, budget, trajectory counts and win targets. No training step reads the post-fit card usage observations.

## Where the signal reaches PPO

The [credit audit](v923_credit.py) reconstructs the actual sampled PPO rows, including all weighted continuation rewards. It holds the rollout value predictions fixed, verifies identical hidden states and win targets and measures the change in the unnormalized advantage for the win-weighted score. Each character and tower has 2,048 units of weight over A and B. The same two panels are used twice. Run `uv run --locked --with torch python v923_credit.py` to reproduce [the aggregates](results/v923-credit.json).

| Score change | Role | Build weight changed | Combat weight changed | Mean absolute Build change | Mean absolute Combat change |
|---|---|---:|---:|---:|---:|
| Full fight to hard cap | Ironclad | 31.7% | 9.7% | 0.03024 | 0.00166 |
| Full fight to hard cap | Silent | 37.0% | 10.9% | 0.05836 | 0.00181 |
| Hard cap to diminishing | Ironclad | 19.4% | 5.5% | 0.00223 | 0.00013 |
| Hard cap to diminishing | Silent | 34.2% | 10.0% | 0.01294 | 0.00042 |

The threshold for a changed row is an absolute difference above $10^{-9}$. Combat advantages stop propagating through the next non-combat decision and use a trace parameter of 0.95 within combat. Build advantages use complete returns. Normalization, shared gradients and later policy updates can influence additional decisions. These figures cannot measure how much a particular action improved.

## Testing Combat trace length

Keeping the diminishing reward, all samples and the Build chain fixed, the [Combat trace test](v926_run.py) changes only the Combat GAE coefficient from 0.95 to 1.0. A terminal score perturbation reaches a Combat decision $d$ steps earlier in the same continuous segment with multiplier $\lambda_C^d$. At a Build boundary, the Combat chain uses the frozen Build value. A longer trace cannot carry the direct score perturbation across that boundary.

Run the following after the matched curve evaluation. The credit script compares both score changes on the same weighted rows and checks Build parity separately. The training runner reconstructs the original optimizer and performs four updates.

```bash
uv run --locked --with torch python v926_credit.py
uv run --locked --with torch python -u v926_run.py
```

For the change from a hard cap to diminishing credit, the [longer-trace audit](results/v926-credit.json) found mean absolute changes of 0.00067 for Ironclad and 0.00373 for Silent, up from 0.00013 and 0.00042. The number of affected Combat rows stayed at 113 and 205 out of 2,048 per character. All Build aggregates were identical. The audit measures how the same reward change reaches sampled actions. It cannot establish better play. The trace change also affects the bootstrapped win targets and may increase variance.
