# Scratch 95 · Can repeated action comparisons teach combat?

Start both learners at the verified scratch-only J checkpoint and optimizer from
step 64, with the same 64 batches of two-hero joint J+W training. Keep the
graph, action set, PPO sampler and JoyRM unchanged. No external weights,
human decisions, card bonuses, deck size, HP or skip incentives.

Compare two pilots with the same simulation settings and optimizer budgets.
At every assisted combat choice, three blindfolded worlds score all legal
actions with four turn continuations each and a four-turn horizon. Use all
fights. In the detached teaching target keep half of the raw logits and the
full search correction. This weakens feedback from the student's own prior.
Replay failed elites and failed Act 2 encounters once more in the per-batch
pool. Add a small combat-only pair loss every fourth transfer step at
restored training decisions in the first elite and Act 2. Re-simulate every
legal alternative on four streams. Reserve the last stream for diagnostics.

- Equal gives each teaching example the same weight.
- Full favors score differences that repeat across hidden worlds. For centered
  per-world scores C use squared norm of mean C divided by mean squared norm,
  zero for flat scores. Weight = 0.15 + 0.85 times this ratio, renormalized
  within each minibatch separately for all actions and for play-only ranking.
  On repeated fight outcomes use the same rule on the first three streams.
  No confidence enters policy sampling, main PPO or terminal reward.

Use the final checkpoint, with and without combat search. Compare to Practice
and the pure-win scratch control. Compare graph off, 1x and 4x at inference
for Full. The main evaluation uses four turn trials and temperature 1 for
combat, with matched floor-one A10 blocks 231100000, 231300000, 231500000,
231700000 plus 0 through 249 per hero. Report full wins, wins with J at least
0.70, both denominators, attrition, combat usage, community comparison and
same-menu graph effects. Fixed Boss and hand panels are diagnostic. Separate
any additional inference screens from the main evaluation. One training seed,
policy-dependent states and repeated use of restored openings limit inference.
Never replace the live advisor.
