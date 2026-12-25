# Graph 25 · Does the first decision get credit for the follow-up?

## Intervention

Retain the Graph 24 simulator, the graph multiplier of 3.5, the parent checkpoint, all 128 training starts, the same two fork locations as the graph-location arm, every legal alternative at both stages, the two-tower optimizer, the calibration, the frozen JoyRM 17 and the eight updates. No labels from people, card-specific incentives, graph agreement, skipping, deck size or remaining HP rewards.

Only change the root quality contrasts. For each first action, let b be the win and q be the already win-gated terminal utility on the greedy path. For the single graph-selected later menu, let b_j and q_j be the corresponding outcomes after every legal choice j and greedy continuation. Use a frozen policy with probability 1/2 on greedy continuation and 1/2 uniform over the legal alternatives including greedy. Use (b, q) if the menu is absent.

- The win quantity stays w = (b + mean b_j)/2.
- The new quality quantity is u = (q + mean q_j)/2, with losses worth zero. Compare u for all action pairs instead of comparing q only between two greedy wins. This changes both credit and eligibility. It does not select the best branch by hindsight. Survival can affect both comparisons.
- Keep the relative logit movement loss, stage weights, hero normalization, 30% win / 70% utility ranking weights, second-stage comparisons and PPO trajectories unchanged. Compare against the archived matched guide and win checkpoints. Verify agreement on every unchanged first-stage win matrix and second-stage matrix.

## Checks and decision

Count rescued starts and reversals on the training branches. Test rankings against the previously recorded stochastic suffixes, using streams 5–8 only as diagnostic outcomes. Those are alternate continuations of the same training states, not independent openings. Report how the policy actually picks in identical menus, graph on and off. Guard against a change in scores without a change in choices.

Freeze all three models before comparing their performance. Greedy solo A10 on new openings 115303000–115303499 and 115901000–115901499, both heroes on every seed. The same actors play with the graph enabled. Primary effect is the change in Pulse highlights per start versus the matched guide. Also report versus win-only, wins, highlights per win, combat utilization and community pick references. Compute 5,000 paired bootstrap samples split by seed block and keep both heroes together. No selection by test results, no change to the deployed assistant. This experiment cannot establish player enjoyment or isolate training without the graph.
