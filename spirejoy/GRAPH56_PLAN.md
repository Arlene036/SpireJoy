# Scratch 56 · Early setup and contested combat credit

Keep the pure victory and strict two-stage controls fixed, both initialized randomly. Compare auxiliary runs descended only from our own self-play. No champion weights, named reward features, human actions, health, graph agreement, deck size or skip rewards. JoyRM stays fixed.

Check a potential defect in the planner. A stopped attack can earn zero defensive credit if the player kills its source. Test the effect of counting cancelled public intent up to the announced threat still uncovered. Keep the old planner as a control. Compare one and two turns with the same number of simulated turn slots per candidate, recording actual work differences. Only the next action is executed. Recompute after every choice. Use a separate pilot to choose search settings, then train on fresh openings with all legal options at sampled decisions. Evaluate learned policies with and without planning and the graph.

Pilot seeds 152000000 to 152000127. Training begins at 152100000. Reserve 152400000 onward for fixed-menu diagnostics. Final A10 test starts at 153100000, 153300000, 153500000 and 153700000, 250 seeds each per hero in each block. Never train on evaluation decisions. Report all wins, conditional proxy rates only for nonempty denominators and rule scores separately from human judgments. No changes to the live advisor.
