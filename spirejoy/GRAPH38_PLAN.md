# Scratch 38 · Learning from low-probability actions

Use the final strict Scratch 37 export for all arms. Both towers descend from the original random initialization and the 2,048-run joy-only stage. No demonstrations, author weights, human responses, named-card preferences, HP, deck size, skip, or graph adherence targets. Keep the graph and full-window JoyRM fixed.

Same A10 openings, 160 batches of 16 trajectories per arm, 4 openings per hero per batch, 2 streams. Sweep each legal option at one sampled eligible draft per first stream, using three continuations with factual replay and whole-menu withholding on a censored alternative. Keep local combat sweeps and four attempts per hard encounter identical in collection design. Never replace natural outcomes.

| Arm | Run reward | Draft temperature | Paired ranking | Auxiliary combat and milestones |
| --- | --- | --- | --- | --- |
| win | W | 1 | No | No |
| joint | (J+W)/2 | 1 | No | No |
| warm | (J+W)/2 | scheduled | No | No |
| rank | (J+W)/2 | scheduled | Yes | No |
| course | (J+W)/2 | 1 | No | Yes |
| blend | (J+W)/2 | scheduled | Yes | Yes |

Divide the combined logits including graph by T on draft decisions only. Use 3 through batch 80, linear decay to 1 by batch 144 and then 1. Recompute the same sampling distribution inside PPO. Ranking compares all pairs in the sampled menus using unassisted (J+W)/2. Require two or more matching non-ties and no reversal across three streams. The auxiliary loss is .02 times the mean softplus of (worse logit minus better logit)/2 on unscaled scores, multiplied per pair by min(1, mean gap/.04). No ranking on other decisions. Measure coverage, disagreement, rare winners and local logit gradients separately.

The last two arms use the identical assisted recipe from Scratch 37, with temporary combat and act milestones in training only, plus local combat PPO and repeated-fight PPO. Separate ranking from temperature with rank versus warm. Compare the combined intervention against course, and assisted versus unassisted using blend versus rank. No auxiliary reward in the strict two-stage arms.

Freeze all final exports. Test each on two disjoint panels of 1,000 new openings per hero with temperature one, one attempt, no search. Select by combined full wins, Act 2 clears, Act 1 clears and mean J on the primary set, in that order. Keep the confirmation panel separate. Report W, J, realized chains, conditional skip sensitivity, direction of advantages, tower exchanges, graph removal and amplification, and policy behavior at shared states. Test confidence intervals refer to opening variability only. Do not deploy to the live advisor.
