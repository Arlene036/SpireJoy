# Scratch 40 paired continuation protocol

All five policies start from the exact Scratch 39 boss checkpoint (random lineage 261206, 2,048 J-only games followed by 10,240 joint games). Both towers are trained. Graph offsets and the rule scorer stay fixed. No imported player decisions or author policy. No card-specific targets, deck size, skipping or health rewards.

| Arm | Natural return | Additional updates |
|---|---|---|
| win | W | none |
| course | 0.5 (J_cut + W) + a M | early combat and boss practice |
| flat | course | course + uniform menu CE |
| fork | course | course + paired menu CE |
| late | course | fork + paired second-act suffix PPO |

96 updates, two PPO passes subject to KL, four openings per update and hero, two policy streams, T=1. One menu on stream one where available, all actions, three continuations. Discard incomplete sweep sets. Every arm collects the same types and scheduled counts of auxiliary samples even when the arm ignores them. Different paths can yield different numbers of choices and trials. M = .50 min(cleared/10,1) + .25 min(acts,2). a declines linearly from step 48 to 80. Same combat auxiliary coefficients as Scratch 39 boss. First act boss practice uses index 256 onward of the previous training bank.

CE coefficient .04. Compute returns centered over legal actions within each stream. For each action take the mean of its three centered values divided by .025 plus the standard error, clip to [-2,2] and softmax over actions. No old-probability multiplier for CE. Compare with uniform CE to distinguish learning relative value from flattening the distribution.

One late opening per hero per step and two streams. Generate the bank on 4,096 independent training candidates per hero using the frozen parent. Hold out the last 16 successes per hero for a separate suffix check. Cycle through remaining openings with fresh policy randomness on repeat visits. Freeze the prefix through Act I. PPO coefficient .50, same return computed only on the suffix. Both actors must use the same graph, no prefix examples. Any capped pair is withheld. Diagnostic suffix starts never enter the full-game results.

Two disjoint evaluation sets, each 1,000 openings per hero. Compare at final step only. Order candidates including the parent by total full wins, then Act II clears, Act I clears and guarded score on primary, with ties favoring parent. Report disjoint replication without reselecting. Also show the independent from-scratch victory-only actor. Compare actual outcomes of identical frozen menus and graph-off sensitivity separately. No result is a human satisfaction measurement. No deployment.
