# Predeclared credit test · Scratch 65

All arms start from seed 561216 without loading policy weights. Keep the combat planner at four one-turn continuations and all sampling temperatures at 1. Both heroes share one policy. Each update batch has 16 paired openings, one attempted sweep per pair, every legal option at each reached sweep. Use terminal returns only. Keep both the clipped on-policy loss and the signed all-action term. No card, skip, deck length, HP or human-choice target.

* full uses only swept draft rows, with draft PPO weight 0.30 divided among those rows.
* mixed includes the ordinary paired return on unswept draft rows. It has the same total draft PPO weight.
* win uses the same filtering as full and only the victory indicator throughout.
* bare uses the full procedure with graph coefficients zero from initialization.

The first 64 batches start fresh with J/2 except win. The next 96 train on (J+W)/2 except win, with half of each batch restarted from fixed simulator self-play prefixes shared across arms. Prefix actions have no gradient. No updates use evaluation outcomes. Hold the actor after 64 batches as a pretraining reference.

Primary comparison is full vs mixed for skip behavior and conditional quality on the fixed panel. Check transfer to both heroes in 1,000 new A10 openings each. Report full vs win for victories and rule highlights, full vs bare and frozen graph ablations for knowledge use. Changing the number of contributing menus also changes variance. The reference panel uses another scratch continuation, so add a matched continuation test. Never label a proxy as human enjoyment.
