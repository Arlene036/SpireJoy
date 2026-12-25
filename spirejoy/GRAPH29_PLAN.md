# Scratch 29 · Milestones and combat credit

The previous end-to-end actor reaches early fights reliably and rarely gets out of Act 1. A separate development sample of 128 openings per hero starting at 119006000, stream 41, showed just seven bosses across 256 runs. Elite fights ended 106 runs. Test a curriculum that still gives combat credit while the run objective changes.

Use the exact joint Scratch 28 practice endpoint for every arm. This actor descends exclusively from our own random initialization. Keep both towers trainable and the graph projection frozen at (1.2, 0.8) on forward gap and reverse supply. Keep graph scores out of rewards. No human actions, named bonuses, hit point, skip, deck-size or floor reward. No deployment.

Train 80 batches of 32 natural A10 runs in each arm starting at 119100000. Each batch uses two sampling streams, two heroes and eight new openings. Preserve all-option draft and combat branches on sampled decisions. All runs use the same optimizer configuration and logit checks. Report the actual numbers of branches and updates. PPO loss coefficients are 0.30 draft, 0.15 other build and 0.55 combat. In the three practice arms 0.35 of the total weight moves from ordinary combat to all-action combat comparisons throughout training.

- win uses full-run victory alone and collects unused combat branches.
- flat uses (J + W)/2 and 0.45 fight completion + 0.20 fight joy for combat comparisons.
- delayed uses the curriculum below with the same combat comparisons as flat.
- immediate uses the same curriculum as delayed and adds 0.35 times capped conversion on the current turn to the combat comparison. Keep the two other coefficients fixed.

For delayed and immediate, use 32 batches of (J + min(1, fights cleared / 8))/2, then 32 batches mixing the same fight term and acts cleared / 2 equally inside the progress term. Last 16 batches use (J + W)/2. J is the independent end-of-run ScratchJoy score with witnessed resource transfer on repeated plays. No change in the scoring function between arms. The local action comparison for practice is an extra loss, kept distinct from the terminal score.

Primary contrasts are delayed versus immediate and delayed versus flat. Evaluate final policies and the delayed checkpoint at batch 64 on two fresh blocks of 500 openings per hero at 119303000 and 119901000 with stream 41. Evaluate graph removal on the first 64 in each block. Record act and encounter outcomes, joy components, matched intervals over openings and graph influence. Count the share of wins that pass the fixed Pulse evaluator only if wins occur. One initialization, no human joy labels.
