# Scratch 137 | Can a policy learn the cost of winning the first fight?

The unit of separation is the opening seed. Discover from 8,192 fresh A10 openings per hero and hold out 2,048 more for diagnostic interventions. Use 1,000 different openings per hero for full-run evaluation, with no restarts. Do not train on older diagnostic or evaluation cases.

## Opportunity collection

Use the self-trained guard. Keep every natural encounter with the first Act 3 boss. For runs that reach the Act 2 boss and stop before the Act 3 bosses, try up to five new policy streams, re-entering at the first available combat decision of the failed encounter. Advance the boundary if the new trajectory completes more battles. Stop on reaching the first Act 3 boss, regardless of how the fight ends. These are training and diagnostic opportunities only.

Branch at the last eligible reward before the first Act 3 boss and the first multi-option play in each of its turns. In each earlier act, take at most 64 training or 24 diagnostic natural boss encounters per hero, in seed order. Use one randomly selected turn and the last eligible reward. Try every legal action, including skip or end turn, on four matched continuations under guard. Verify unchanged replays. Never use the first replay stream for credit. No named cards, human decisions, HP, skip, deck size or graph agreement in the reward.

## Factorial experiment

For a boss and the fight immediately following it, score each as 0.7 clear + 0.3 battle JoyRM. Missing encounters receive zero. On the first Act 3 boss the following fight is the final boss. Record full victory separately. Compare credit from the first fight alone with equal credit for both fights. For the second factor compare fitting with the original search offset and fitting with an additional search-free distribution target based on repeated advantages. Keep the input graph and deployed sampling temperature fixed. Use the same starting point and identical batches across variants. The prespecified primary model is tandem, using both fights and the additional target.

Keep all negative outcomes and ties. Evaluate the fit to the raw network and the searched distribution separately. Recheck decisions with terminal wins on fresh streams and report natural wins separately from all conditional experiments. Hold-out results cannot select weights. Do not install any of the research policies.
