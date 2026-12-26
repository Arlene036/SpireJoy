# Scratch 57 • Learning before the first win

Freeze the one-turn guard planner and the independent terminal JoyRM. Reuse only our own random-start, Joy-only PPO prefix from wide step 64. Reset Adam at the stage boundary for every arm. Binary control trains from the identical random start on both blocks. No expert, user trajectory, preferred card, live writes, HP, skip, size or graph agreement reward.

Stage one uses 64 × 32 games starting at 152100000. Stage two uses another 64 × 32 starting at 154100000. Every batch pairs streams by opening and character. Sweep the same schedule of entire legal menus. Hold out 154400000 onward for a common menu panel and 155100000 / 155300000 / 155500000 / 155700000 for evaluation (250 openings each per hero).

Strict uses (J+W)/2. Cross two additions only during stage two. Course adds .30 C to the terminal target. C interpolates from min(1, fights cleared / 4) to an equal mix of min(1, fights cleared / 10) and acts cleared / 2 (first two acts). Distill also trains the unaided combat logits by cross-entropy against the fixed planner distribution on the actor's own legal menus. Draw up to 1024 menus per update, 64 per minibatch, T=2/3 relative to the planner offset. Keep the PPO pass on the exact sampled logits before the auxiliary pass. Full uses both additions. Factorial matches rollout counts, not optimizer steps or CPU time.

Report full victories and rule highlights among victories separately, use first boss reach and kill and raw combat without planning as early learning probes. Check paired uncertainty by opening, planner alignment on fixed menus, graph removal and the risk of stronger combat suppressing speculative builds. Treat any deployment candidate as offline. No live promotion.
