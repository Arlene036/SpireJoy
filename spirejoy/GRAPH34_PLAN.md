# Scratch 34 · Credit for later outcomes

Use the frozen starting point recorded as the Scratch 33 win export, descended from random seed 261206. No human decisions or external weights. Both characters share the policy and train together. Preserve J, the directed graph at 1× and temperature 1. No direct rewards for HP, a short deck, card identity, skipping or graph compliance.

Each arm uses 32 batches of 8 new starts from 124100000 per hero and two policy samples per start. At one random eligible draft menu on the first path, try every legal action using three common policy streams per action. Check exact replay of the factual action on the first stream. Center each action's mean outcome under the old policy. Do not replace natural paths. Keep learning rate, epoch limit, PPO clips, local combat panels and four attempts from the first elite and boss decision unchanged, except that win uses only full-run W. Compute local panels in win only for diagnostics.

- win uses only full-run wins. The starting weights already learned from earlier self-play.
- bridge adds 0.15 for any elite clear and 0.35 for Act 1 to (W + J) / 2.
- horizon replaces the two milestones with 0.10 for Act 1, 0.20 for Act 2 and 0.20 times clipped progress (final floor minus 1) / 48. This tests the combined change, including removal of the elite term. Keep J independent of progress.
- confirm uses horizon and an auxiliary draft loss. A non-top action with probability below 1% must uniquely lead on each of the three streams. Only then use a pairwise logistic loss that raises this action against the old top one. Average over all swept menus, including those with zero loss. Coefficient 0.01. No player examples.
- single uses the same horizon and number of auxiliary comparisons as confirm would on its own batch. Sample uniformly without replacement from all rare winners in the first stream alone. Actual policy paths can differ across arms, so realized budgets may differ. Measure the difference.

Log how many branches reach Act 2 and clear it, record rank disagreement and verify that sampling and training score the same policy. In a separate frozen-policy check, measure how reward rankings transfer to held-out streams. For natural policy tests, use the same two blocks of 500 fresh A10 openings per hero starting at 124303000 and 124901000. No restart or action search. Compare full victories, Act 2, Act 1, J and realized interactions. Read results as paired estimates for one training initialization. Use the parent unless an arm improves complete wins or improves Act 2 clears without reducing Act 1 clears in aggregate. Treat selection results as descriptive.

The pretraining and strict two-stage replication are unchanged. The separate pre-training diagnostic with up to 12 attempts per fight on 128 different starts per hero is excluded from training and main evaluation.
