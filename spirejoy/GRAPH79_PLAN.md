# Scratch 79 | Early credit, routing and realized builds

Screen the previous scratch policy on 100 development starts per hero, then replay every failed Act 1 fight with four fresh streams at each of two combat temperatures. Resampling holds all earlier choices fixed. A failure across eight trials does not prove the encounter unwinnable.

All arms use the same randomly initialized two-tower backbone. Resume our own first-stage checkpoint and Adam state at batch 64. No human action targets, previously trained author, card preferences, HP, skip or deck-size rewards. Keep the fixed, independent terminal JoyRM and public search. Use all fresh starts in the second stage. No late reset positions. Run 64 more batches and export the halfway point.

Terminal treatment A counts distinct cleared boss acts among Acts 1 and 2. It has no card-specific components. It explicitly changes the objective, so the exact two-stage request is tested separately.

| Training arm | Batches 1–64 | Batches 65–128 | Graph |
|---|---|---|---|
| strict | J/2 | (J + W)/2 | on |
| full | J/2 | (J + W + A)/2 | on |
| bare | J/2 | (J + W + A)/2 | off throughout |
| win | W | W | on |

Each second-stage batch uses eight random openings per hero with two continuations each. At one decision per first continuation expand every legal option. Schedule two map slots, one rest-site slot, three draft slots and two combat slots per hero. Record menus never reached separately. Use two replications for draft options and one for each other action. No future outcome is an actor feature. Reserve openings from 199100000, 199300000, 199500000 and 199700000 for final paired evaluation with 250 starts per block and hero. Use a separate graph-response panel. Compare raw victory, conditional highlight frequency, first two act clears, realized card interactions, graph removal and preference distributions without selecting a checkpoint on the test set.
