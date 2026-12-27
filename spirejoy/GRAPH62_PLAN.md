# Scratch 62 · Self-play restarts

Question. Does allowing the scratch actor to practise reachable late states make terminal victory informative, and does the benefit survive removal of all restarts?

## Discovery and sampling

This protocol follows inspection of the first training-only bank, before the PPO comparison. All roots come from project self-play at A10. The frozen strict actor had 2,048 J-only and 6,400 joint runs starting from random weights. No author model, human action, or card rule is used for selecting roots. The initial screen of 6,144 starts per hero in the 164000000 block found 60 Act 3 entries and zero wins. The first extensions and 1,024 last-boss trials found four winning continuations on one Ironclad opening. Increase exploration to 756 Act 3 attempts per hero with five sampling schedules and 32 trials from each additional distinct last-fight state. These are search attempts, never test wins or policy training actions.

Use the trace of decision kinds, legal counts and choices to reset the simulator. Only decisions after the boundary enter PPO. Keep prior combat history for the same whole-run terminal JoyRM, preserve the graph, and resample with new streams. Test uninterrupted greedy equivalence including events and suffix graph values. Include three kinds of final-fight roots where available, inside a successful trajectory, at the start of its final battle and at the start of a general reachable final battle. If no successful continuation exists for a hero, use reachable final fights only. No reward for reaching a checkpoint. The sampling distribution intentionally oversamples difficult states and successes. It does not estimate ordinary game value.

## Experiment

Use 32 batches of 16 paired starts each, with both heroes equally represented. Half the pairs start at floor one on fresh seeds. The remaining four pairs per hero start at a final encounter, its preceding boss, Act 3 and Act 2. The final slot alternates between inside successful trajectories, the corresponding boss starts and other last-fight starts. Sample openings uniformly in a deterministic round robin within each stratum before varying prefixes. Use the same initial simulator seeds and sampling streams for every training arm. For the opening controls, replay no prefix. The opening controls can have longer trajectories and see different menus. Equal episode count does not ensure equal decisions or compute.

| Key | Incoming project checkpoint | Reset | Terminal objective |
| --- | --- | --- | --- |
| full | strict | mixed | (J + W) / 2 |
| joy | strict | mixed | J / 2 |
| open | strict | none | (J + W) / 2 |
| win | pure W | mixed | W |
| pure | pure W | none | W |

The win arm shares selected reset states, including decks built by a J-trained explorer. The pure arm resets no states and uses the same openings without imitating the explorer. The two W arms start with the same original randomized tensors. All arms use unit temperature, the fixed graph, the same legal one-turn combat search, paired clipped PPO and exhaustive legal-action forks at sampled draft and combat menus. J uses the same settled evidence from all fights. Count wins, **disagreements** in W across paired returns and within menus, and distinct openings producing those disagreements. Show results for both heroes. Distinguish attempts, repeated starts and independently sampled wins.

## Held-out evaluation

Freeze all terminal checkpoints. Evaluate continuous games from floor one, 1,000 new A10 starts per role in the four 1651/1653/1655/1657 blocks. Compare against the parent and both pure-W controls. Test graph disabled and amplified fourfold on full. Report sampled and separate greedy policies. Repeat identical-menu graph tests and measure learned logits without the graph. No retuning on test. A win needs both last bosses, and a proxy highlight additionally needs the previous independent Pulse cutoff. Report missing conditional rates for zero wins. Human taste remains unverified. The threshold is over 70% of wins, with more proxy highlights per start than the pure-W control. Early clears, deck size, skips, community draft rates, card usage and repeated-state performance are diagnostics only. Do not deploy.
