# Scratch 136 | Learning backward from boss fights

Use a fixed, randomly initialized lineage (guard), 8,192 new natural openings per hero for training discovery, 2,048 for held-out diagnostics and 1,000 untouched A10 openings for evaluation. Keep all discovery outcomes including failed and capped games. Exclude capped games from fitting. Never use any previously found endgame, card filter, named move, human label or outcome filter on the chosen fight.

## Sampling

Take the first 96 / 128 eligible openings per hero at the Act 1 / Act 2 boss (32 / 48 for diagnostics) in seed order. Use all Act 3 bosses. Sweep every legal action on a uniform turn's first multi-option play in each earlier boss fight and on every such turn in Act 3. Include the last multi-option draft in the same act before the fight when present. Skip duplicate Act 3 drafts for the final boss. Verify every unchanged replay. Four paired continuations per legal action, ignoring replay stream zero. Retain ties.

Where an Act 3 fork reaches the last boss, also start from one sampled prefix at the final boss per opening, independently of its eventual outcome. Never choose a prefix for its quality or winning action. Replay the prefix under the original policy before using it. Group slices of one opening together in uncertainty estimates. Record late failures even if there are no terminal positives.

## Comparisons

Fit the two private towers from the same guard checkpoint with a common per-menu target. Test a shuffled curriculum against late-to-early order, with the same examples, counts and number of optimizer steps. Also test removing the separate full-run bonus and training combat at half the usual search offset. Include inference-only search changes. Keep graph, navigation and temperatures fixed in the main comparisons. Test graph sensitivity separately.

Terminal labels combine beating the relevant boss, its battle utility, short-window advancement and a full-run victory bonus. Keep the independent JoyRM and proxy threshold unchanged. No reward for graph compliance, names, player actions, HP, skipping or deck size. The default policy is reverse with normal search. No checkpoint selection on the new diagnostic or test openings. Report the complete test counts including any failures. Do not deploy.
