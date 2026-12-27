# Scratch 77 | Can the combat network learn from its own search?

The [development fork](results/graph77-fork.json) used 128 training starts. At the first
multi-option boss decision, compare all legal actions over four continuations each.
The search-assisted actor beat its neural-only first-action distribution on both heroes.
Selecting a winner by two continuations failed to transfer clearly to the other two.
These starts guided the experiment. They cannot measure generalization.

- Retain the random-origin training recipe, data schedule, signed graph, optimizer,
  64 joy-only batches and 32 joint batches of [Strict](GRAPH76_PLAN.md).
  Never load an author policy, human decision, or original game advisor.
- Change one thing in stage two. On combat batches, minimize forward KL from
  softmax of the public search offset to softmax of neural logits alone, over
  legal actions. Add it at weight 1 (Full), .1 (Light) or 0 (Strict) inside
  the combat coefficient. No boss-clear auxiliary. Both towers still use the
  independent terminal scorer. No reward for following search or the graph.
- Primary transfer check on the same 512 evaluation boss starts as before, paired
  first-battle clears without search, Naked vs Control (Full vs Strict).
  Also compare Full vs Strict with normal search. Compare held-out neural KL
  to the search distribution and tie-aware agreement on identical battle menus.
  The boss bank has prior aggregate evaluations. Treat it as a regression panel.
- From floor one, use four new 250-opening blocks per hero at A10, starting at
  195100000, 195300000, 195500000 and 195700000. Report victories, joy victories,
  first and second boss progress, and card selection post hoc. Check combat
  temperature .3 on both (Cold vs Sharpen), graph off and x4 at inference,
  and prior policies on identical openings. Compare graph ranks on a separate
  panel starting at 194700000. Keep the pure win control, including zero updates.
- Higher imitation quality alone does not qualify the policy for adoption.
  Keep this an offline candidate. No tuning on test outcomes.
