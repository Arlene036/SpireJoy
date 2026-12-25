# Scratch 30 · Combat practice and delayed effects

Start each arm from the same self-trained staged endpoint in graph29. Preserve the public inputs, actor, sampling temperature and fixed graph coefficients. No author weights or human gameplay data. No bonuses for an individual card, HP, card count, skipping, depth or obeying the graph.

Use 64 batches of 32 A10 runs with two streams per hero for eight new seeds per batch starting at 120100000. Retain all-action draft comparisons. Each sampled combat state also branches to every legal action through the fight. Keep the last two eligible fights. Match natural episodes, report actual branch counts and elapsed training time. Hard practice uses more simulation.

- win receives only W throughout. Discard the local comparisons.
- uniform samples one decision per fight, with the previous scorer.
- hard samples up to five distinct decisions in each elite or boss and one elsewhere, with the previous scorer.
- settled uses the same sampling as hard with additional end-of-fight credit for observed delayed damage and productive status transfers. Keep coefficients fixed.

For practice use the prior boss phase for 48 batches and the joint phase for 16. Preserve the same local objective (0.45 clear + 0.20 fight score), using each arm's own score. The main comparisons are hard minus uniform and settled minus hard. The reward experiment examines attributed delayed results rather than the presence of statuses alone. Check score differences on a separate development set, including ambiguous observations and negative controls.

Evaluate each arm on two disjoint sets of 500 A10 starts per hero at 120303000 and 120901000 with stream 41. Report full victories, fixed highlight counts, completed acts, first elite and boss outcomes, floor, common previous score, extended score, productive chains, graph use and individual pick opportunities. Use paired intervals over starts. These are diagnostics under one training seed. No changes to the installed advisor.
