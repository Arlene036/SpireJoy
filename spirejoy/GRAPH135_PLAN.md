# Scratch 135 | Does a draft produce training opportunities for the combat tower?

## Fixed design

Start from the self-trained guard towers for both heroes. Reuse the frozen draft roots and all action returns from Scratch 134, with the same training and diagnostic split. For every legal reward action (including a skip when offered), replay the prefix through the chosen action. Let the frozen actor continue. When an offered card becomes playable, select its first legal play menu and a uniformly sampled multi-option play menu **from the same fight**. Match by card identity, so other copies can match. Discard neither difficult situations nor lost fights. If no use is observed, both treatments share the same random subsequent play. If there is no subsequent menu, retain the draft and report missing combat coverage. Sweep every legal action at each selected state, with four continuations after replay verification. Action counts may differ. Share a sweep when the menus coincide.

For each training start, give each available reward branch equal weight and keep the same build supervision, batch order and update count. Fit the private towers for six epochs using the same Q, KL and raw network anchor as the earlier matched study. Compute one scale for combat on both sampling methods together. The actor never sees a flag saying which card inspired the sample. No reward for following a graph, skipping, deck size, HP, a card name or any human decision.

| Policy | Training play state | Combat probability movement limit |
| --- | --- | --- |
| random | Uniform within matched fight | 0.12 |
| first (primary) | First legal use when present | 0.12 |
| wide | Uniform within matched fight | No final clipping |
| focus | First legal use when present | No final clipping |

The wider treatments retain the prior and the two-half support check. No clipping change in the build objective. Compare first with random, focus with wide and both with the starting actor. Keep the prior primary, two-stage and binary recipes as reference points. Test guard, first and focus without combat search as well. Score 1,000 new paired starts per hero and actor with unchanged simulator, observation, graph and temperatures. Report wins, strict proxy joy wins (win with J ≥ 0.70), clear rates, repeatable engine use, real offers and use. Keep the live assistant unchanged.

## Checks outside training

On independent roots, compare Q, probability of playing a matching card, and movement toward or away from actions with better returns. Report graph-off and fourfold inference contrasts on fixed draft menus. A separate diagnostic will test whether a late engine is visible to a run-average reward by inspecting adjacent wins and terminal fights. Do not use it to change the win definition or select a checkpoint.
