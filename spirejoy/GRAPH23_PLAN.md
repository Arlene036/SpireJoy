# Graph 23 · Which decisions get credit after an early pick?

## Hypothesis

When both towers explore the whole suffix, a poor combat continuation can erase a useful build decision and vice versa. Hold the partner to its deployment choice during one tower's exploration. A useful update should increase high wins per start on new openings and preserve the gain among common wins. A replay where we choose the best outcome after the fact cannot establish either claim.

## Frozen comparison

Use the same Graph 21 soft parent, original 64 starts per hero, two menus per start, every legal option and the original simulator. One menu prioritizes the largest graph support weighted by low policy probability. The other is sampled from the remainder. No named cards, human picks or human ratings are targets. Keep the graph and the terminal rules fixed. Sampling can change the subsequent states and legal actions. The policy RNG is paired by decision index, with a draw consumed even on a fixed tower. The simulator does not receive the policy RNG.

| Train arm | Suffix data per option | PPO per tower | Root estimates in two blocks | Utility |
| --- | --- | --- | --- | --- |
| guide | build samples × 2 and combat samples × 2, greedy partner | its two sampled runs | average both hybrids for each stream | frozen JoyRM 17 percentile |
| win | identical to guide | identical to guide | identical to guide | win indicator |
| joint | both towers sample × 4 | streams 1 and 2 | average streams 1 and 3, then 2 and 4 | same percentile |

The joint control matches four simulator continuations and two sampled runs per tower. It has four independent policy streams for ranking, while the hybrids share two streams. This is a comparison of training recipes. For a narrower intervention compare the matched first two streams separately. The greedy suffix is held out of training. PPO uses only the natural prefix runs and voluntary actions on the sampling tower, with the other repeat of the same forced action and suffix mode as baseline. Root ranking uses the paired estimates. Keep the optimizer, learning rates, clipping, KL checks, graph weight 3.5 and 8 passes fixed across arms.

## Readouts

* Factorial diagnosis at identical forced roots. Compare neither, build only, combat only and both sampling. Average streams within actions, actions within menus and menus within openings. Report paired bootstrap intervals on whole openings. Separate training-menu evidence from fresh end-to-end tests.
* Estimate whether the within-menu ranking transfers to the greedy suffix. Compare the same two-stream joint policy against hybrids, then the four-trajectory training estimators. Average tied actions. No greedy outcome, Pulse event or card identity enters the fit targets.
* Greedy A10 evaluation on 113303000–113303499 and 113901000–113901499, 1,000 starts per hero per arm. Primary contrast is guide minus win on Pulse highlights per start and the conditional share of highlights among wins, with hero-specific and paired differences. Guide minus joint estimates the change due to the new recipe. Report regressions, common wins, card offers and realized mechanics. No new cut or best-of-N policy. Reserve the first 64 starts of each block for diagnostic graph toggles.
