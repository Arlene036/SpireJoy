# Graph 24 · Can a second draft fork teach the policy what to do after an investment?

## Fixed before sampling

Start with the same two-tower Graph 21 soft parent. Use all 1,043 legal actions at the same 256 menus from 64 training starts per hero. For each root option, run the greedy parent and consider the next four reward menus with at least two options. If there is no such menu, keep the greedy outcome and mark the missing second opportunity. A uniform draw from available menus defines the random-location arm. Among menus of that exact width the graph arm prefers the one with the most distinct candidate names linked in either direction to the acquired card while held, breaking ties by maximum graph support. Skip or an absent root can still explore a menu with high general support. Ties prefer the random location. Selection uses only the simulator's visible cards and menus in the training prefix. No terminal score, future combat evidence, held-out label or name-specific rule is used for location selection. This offline sampler is never used to play a test game.

At both selected locations, restore the identical pre-action state and run **every** legal option, including the original choice, to termination with the same greedy parent. Reuse coincident locations. Require exact factual replay and recompute directed features. The sampling budget is identical by construction. Menu position is a potential confound. Compare outcomes within root and within opening. Equal weight across legal actions within menu, menus within opening. Report missing opportunities, ties, position, route-specific choices, terminal scores, and high-win differences. No branch chosen retrospectively goes into evaluation.

## Fitting and controls

Train three arms from the same checkpoint. Use a separate build and combat final block and heads, shared across heroes. Train the natural PPO actions and the combat-only sampled suffix PPO actions, never greedy or forced choices. Do not give PPO the noisy sequence of randomly sampled later drafts. Keep the 8 Adam passes, initial slope cap and trust limits. Add ranking gradients for the original menus and the second menus, each at half of the ranking weight. Root return is the equal mixture of the greedy continuation and the mean of legal second-choice outcomes. Secondary actions use their own terminal outcomes. Keep the direct graph multiplier at 3.5 in all arms.

* **guide** uses graph-selected menus and the frozen JoyRM 17 percentile utility. Reserve 70% of the ranking weight at each stage for quality differences between paired wins and 30% for differences in win probability. At the root use the score of the greedy win for paired quality when both options win on that continuation. At the second stage compare the resulting wins directly.
* **random** uses identical learning rules on the matched random menus.
* **win** uses the same graph-selected simulations as guide but learns only from W. No ranking gradient for equal win probabilities.

Each arm uses the same graph during training. Test which preferences remain after it is removed. An archived control, the Graph 23 guide, tests the entire recipe change, including the altered rankings. This contrast cannot identify the contribution of each change. No reward for graph compliance, specific picks, HP, skipping or deck size. No human decision labels.

## Deployment evaluation

Evaluate all four policies on greedy solo A10, 114303000–114303499 and 114901000–114901499, a total of 1,000 fresh starts per hero per arm. Primary contrast is guide minus win in fixed Pulse highlights per start. Also report win rate, highlights among wins, guide minus random, same-win reversals, full-game card exposure, actual combat use, fixed-menu graph ablations and training checks. Resample openings within the two blocks, keeping roles paired. No policy substitution, tuning on these test games or live deployment. The fixed panel of 941 menus is a diagnostic. No claim about human enjoyment follows from Pulse alone.
