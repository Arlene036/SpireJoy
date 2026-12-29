# Scratch 80 | Test combat search before blaming the reward

Development screen on the frozen strict actor from Scratch 79 used 160 openings per hero. Removing search or broadly limiting its influence cost early boss clears. For the new treatment, on turns 1–2, limit the maximum per-world search gap to 36 from 108 only when the selected first-turn continuation and the leader both stay in combat, the alternative covers at least as much incoming damage and kills at least as many enemies, and uses no potion. Exclude End Turn and potions. This is an estimate from sampled worlds, not a safety guarantee. Keep normal sampling and PPO replay consistent. Compare training under the switch with changing search at inference alone. Retain the previous strict and act-credit arms as controls.

All arms use the same randomly initialized two-tower backbone. Resume our own first-stage checkpoint and Adam state at batch 64. No human action targets, previously trained author, card preferences, HP, skip or deck-size rewards. Keep the fixed, independent terminal JoyRM and public search. Use all fresh starts in the second stage. No late reset positions. Run 64 more batches.

Terminal treatment A counts distinct cleared boss acts among Acts 1 and 2. It has no card-specific components. It explicitly changes the objective, so the exact two-stage request is tested separately.

| Training arm | Batches 1–64 | Batches 65–128 | Graph |
|---|---|---|---|
| strict | J/2 | (J + W)/2 | on |
| full | J/2 | (J + W + A)/2 | on |
| bare | J/2 | (J + W + A)/2 | off throughout |
| win | W | W | on |

Each second-stage batch uses eight random openings per hero with two continuations each. At one decision per first continuation expand every legal option. Schedule two map slots, one rest-site slot, three draft slots and two combat slots per hero. Record menus never reached separately. Use two replications for draft options and one for each other action. No future outcome is an actor feature. Reserve openings from 201100000, 201300000, 201500000 and 201700000 for final paired evaluation with 250 starts per block and hero. Use a separate graph-response panel. Compare raw victory, conditional highlight frequency, first two act clears, realized card interactions, graph removal and preference distributions without selecting a checkpoint on the test set.
