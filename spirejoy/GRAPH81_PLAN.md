# Scratch 81 | Training with self-generated late starts

Test whether a wider set of draft interventions and late starts can provide full-game victory differences. Share the same roots, legal moves, paired random streams, training budget and standard three-turn combat search across four arms. Retain the independent rule model. No author weights, human actions or ratings, card preferences, deck length, skip or HP reward.

| Arm | Batches 1–64 | Batches 65–128 | Graph |
|---|---|---|---|
| strict | J/2 | (J + W)/2 | on |
| full | J/2 | (J + W + A)/2 | on |
| win | W | W | on |
| bare | J/2 | (J + W + A)/2 | off |

A counts the first two boss acts cleared. The same self-trained stage-one policy produces a shared training pool for all arms, including the controls. Use 64 distinct starts per hero, 48 tries per start, and up to 96 additional tries on each of 12 advanced paths per hero. Stop each search at its first win. Selection uses only run win, cleared bosses and floor reached. Include reachable failures. The pool may favor states that the joy policy with graph steering reached. Its actions only reconstruct starting states. No imitation, best-path return or forced prefix enters PPO.

Each hero and batch has four fresh starts with two reward drafts, a combat and a route opportunity. Four further starts per hero restore one draft per act and a boss combat. In the two advanced groups alternate broad coverage and the deepest states, preferring a successful prefix if available. Repeat rare starts as needed, log the number of distinct prefixes, and evaluate from floor one without retries. Each pair has two independently sampled trajectories. Expand every legal action at the selected decision in the first trajectory. Use two trials per legal draft option, one per other option. Validate that the first replication of the sampled action reproduces its episode.

Primary comparison uses strict vs win. Measure the extra act term with full vs strict and the graph with full vs bare, off and a fourfold diagnostic. Compare strict vs prior as a combined change to schedule and training starts. No claim that these isolate coverage alone. Auxiliary checks set combat T to 0.3 for strict and full only at evaluation. All use the final checkpoint. Reserve four blocks of 250 starts per hero at 203100000, 203300000, 203500000 and 203700000. Restarts and retry-assisted wins are never evaluation wins.
