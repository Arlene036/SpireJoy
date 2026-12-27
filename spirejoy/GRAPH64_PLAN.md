# Controlled exploration from scratch

Freeze this protocol before fitting. No author weights or human play labels. The disjoint planner screen uses 128 starts per hero from 168000000 and the preceding wide scratch actor. The primary search takes the two-turn intervention that improved pooled first-boss clears in that screen. It debits the second turn's attack intent and stratifies the second choice. Do not tune it on test states.

Use the verified random-start 2,048 joy-only and 6,400 joint prefixes or the matched victory-only prefix. Continue for 48 batches of 16 pairs. All arms have the same restart curriculum, paired streams, all-choice forks at selected menus, PPO, and 0.25 signed uniform menu auxiliary. Stratify restarts across last drafts, final fights, later drafts, and Act 2 battles. Shuffle openings within each stratum. Keep eight fresh pairs. Score J on the full game, update only after the cut. Prefixes come from scratch self-play. Start streams at 64000 and new openings at 168500000.

- full uses joint reward, corrected two-turn search, and T = 3 at draft menus.
- win uses only terminal W with the same suffix settings.
- unit uses joint reward and T = 1 at drafts.
- plain uses joint reward and one-turn search at draft T = 3.
- Evaluate full at T = 1 and unit at T = 3 to isolate training effects. Check the unmodified prefix and graph off and fourfold on full. All combat and remaining temperatures are one. Search has the same ceiling of twelve simulated turns per candidate in each training arm.

Run 250 starts each from 169100000, 169300000, 169500000 and 169700000 for each hero and configuration from floor one. Report W, frozen Pulse-qualified wins per start and per win, Act 1 and 2 clears, full J, card use and skips. A zero win denominator is undefined. Use same-opening contrasts. Previous fixed menus, human pick rates, and the archived slow setup hand are diagnostic only. No named card or human action targets. No health, deck-size or skip reward.
