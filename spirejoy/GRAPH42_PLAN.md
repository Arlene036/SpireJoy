# Scratch 42 | Does repeated difficult combat transfer to new runs?

Start from the self-play hold41 policy, including Adam moments. Its root is 401729, with 2,048 joy-only runs followed by 4,096 fine-tuning runs. The graph stays fixed. All variants receive 96 batches of 16 natural runs. Each batch has four openings per hero and two sampling streams. Sample one draft menu when present on the first stream for each opening. Cover every legal option once with paired suffix randomness.

* **win** uses full-run victory only. Keep optimizer moments unchanged on a batch with no signal.
* **base** uses the parent objective, capped progress and local training on natural games.
* **joint** adds one first-boss replay group per hero and one pair of Act II rollouts per hero per batch.
* **combat** uses the joint samples and updates the combat-specific transformer block, final norm and head only. Freeze all shared representations, graph and build parameters. Check exact build export equality.

All training uses A10 simulation. Each boss group contains six fresh policy attempts, plus one original attempt used for verification only. Use leave-one-out clearance or rank of actual damage if every attempt loses. Start Act II from the same parent prefix, sample two independent continuations and learn only on their suffix. No HP, deck size, action name, skip or graph compliance reward. Use the full trajectory joy score for the main games and the Act II onward score for suffix training. Keep the parent's coefficients and add 0.45 for boss practice and 0.5 for paired Act II. No selection on training returns.

Reserve the last 512 of the 4,096 bank openings per hero to test local transfer. Full-run evaluation uses independent paired starts, 1,000 per hero at temperature 1, with no assistance or restarts. Inspect the randomly initialized victory-only comparator from the original random-root run as well as the matched continuation controls. Primary endpoints remain full-run wins and independently defined joyful wins. Report Act I, Act II, average floor, proxy joy, play receipts and graph sensitivity as diagnostics. More practice costs extra interactions. Distinguish what the model can do on the fixed parent's decks from what it builds on a fresh run.
