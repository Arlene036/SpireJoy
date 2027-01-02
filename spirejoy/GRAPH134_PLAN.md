# Scratch 134 | Do follow-up decisions change the value of a play?

Use the self-trained guard towers with the same search, graph, navigation and terminal JoyRM for both heroes. Collect on new starts, choosing a random multi-option play immediately preceding a multi-option follow-up if available, otherwise a random multi-option play. Independently sample one draft. Force all legal alternatives. For every play leading immediately to another multi-option selection, also sweep the full second menu. Four paired continuation streams after an excluded replay check. No human inputs, card-specific preferences, reward for obeying the graph, HP, skips or deck size.

Use the same train splits (384 starts per hero) and diagnostics (128 per hero) across treatments. Optimize the private build and combat towers. Keep an anchor on the unassisted combat logits. Replace per-option multiplicative clipping with interpolation that bounds the total probability moved per menu to 0.12. Freeze the shared block. Supply the same primary play and draft examples to each cell.

* solo learns play outcomes under the original continuations.
* split also trains follow-up decisions directly, keeping the same play target as solo.
* chain is primary. Replace the value of each play with an immediate second menu by its expected value under a better second choice. Select the distribution on one half of the rollouts and evaluate it on the other, then reverse. Do not give the parent network future tokens.
* pulse applies the same procedure and includes 25% of the immediate battle's realized quality, even on defeat. The reporting threshold stays unchanged.

Evaluate all four against the guard starting policy, initial two-stage practice recipe and win-only binary baseline. Evaluate the primary and guard without combat search too. Use 1,000 paired new A10 starts per hero per configuration. Record full victories, proxy joy victories (victory with whole-run J ≥ 0.70), Act 1 and Act 2 clears, consistent use of engines across two wins, usage, and community pick rates. Compare chain with split for the credit assignment change and guard for total change. Use independent trees to measure local distributions with and without graph, exact child choice changes, and expected returns. Do not promote a model based on targets or proxy alone. Keep the live advisor untouched.
