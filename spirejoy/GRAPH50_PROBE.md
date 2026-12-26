# Handoff follow-up

The held-out panel showed a gap between committing a turn and taking only its first action. Test learning a later action on the same sampled turns. Compare a first-action arm and a position-mixed arm trained on the same paired states, starting tensor, randomized order and number of updates. Each turn has a choice at the first position and at least one later nontrivial standard play menu. Sample at most twelve such turns per run. Mix in one random later position half of the time. Keep the same draft and natural continuation training in each arm. Labels come exclusively from the training simulator.

Test both policies without any search on 1,000 new runs per hero, along with the unchanged reference and turn-score model. Primary outcome is A10 wins. Track Act I, rule proxy, and actual offers. Do not promote on panel agreement.
