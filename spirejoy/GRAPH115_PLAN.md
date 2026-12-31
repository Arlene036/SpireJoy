# Scratch 115 · Does delaying victory feedback change the policy?

Compare the same random start (561216), tasks, action sampling, simulator and
early optimizer with J/2 or (W+J)/2 from the first batch. Count genuine full
victories on main and fork trajectories separately. Check every update and
the Adam state at 64 against the Joy-only archive. If identical, use the
common continuation to 128 and count it once. This tests the return schedule
alone. The 128-batch pure-W reference also differs in search and auxiliary
training and cannot identify a single effect.

Separately train a matched continuation of our batch 152 parent through 176
with the Focus schedule. Compare uniform battle averaging (Mean), the existing
earned four-per-act credit (Focus), and weighting later encounters more
heavily (Late). Each uses W plus rule Joy, never remaining HP, card names,
graph agreement, deck size or specific user actions. Keep the independent
evaluation on J >= .70 and an actual full win. Do not tune the evaluation
threshold. Check later expression in all arms including failed runs. Report
conditional late scores with exposure and selection bias. Measure changes in
battle actions on the same unfitted hands and recheck changed first choices
with independent continuations. Keep all legal actions in each selected fork.

One thousand fresh A10 starts per hero in four blocks of 250, beginning at
278100000, 278300000, 278500000 and 278700000. Matched inference including
search and graph diagnostics. Analyze by opening, not by individual battle.
No deployment.
