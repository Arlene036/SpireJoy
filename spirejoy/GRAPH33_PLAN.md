# Scratch 33 · Learning from unlikely actions

Start from the exact Scratch 32 Milestones actor in all arms. It descends from self-play with seed 261206. Freeze the existing graph projection at 1×. Keep the same rule model and temperature 1. Use 48 batches of eight new openings per batch from 123100000, both heroes, two policy samples, at most two PPO steps per batch. Sweep one draft menu where available on stream 1 for each opening and hero. Enumerate all legal choices on these menus. The natural budget per arm is 1,536 games. Branch simulations cost extra.

- win uses terminal victory alone.
- ppo uses the same milestone rewards, single-action combat panels and elite/boss rehearsal as the parent.
- smooth adds a direction-blind pairwise penalty on enumerated draft menus. Weight every pair by the absolute difference in terminal returns but put equal probability on either ordering.
- rank uses the same coefficient and weight and prefers the higher return of the two.
- dual also ranks all legal action pairs on combat panels by the existing local score.

Average the pairwise logistic cost over all unordered legal pairs within each menu, then over menus. Ties carry zero weight. Add 0.20 times the draft term and 0.05 times the tactical term where applicable. No bonus or loss refers to a named card, skipping, deck size, HP left, a person's actions or agreement with the graph.

Use two independent blocks of 500 unseen openings per hero from 123303000 and 123901000. Report full victories, enjoyable wins when defined, Act 1 and Act 2 clears, rule J, early productive clears and discard follow-through. Compare ppo vs win, smooth vs ppo, rank vs ppo and smooth, and dual vs rank. Scores are proxies. No claim of human preference from simulator metrics. Checkpoint selection for a research default prioritizes full wins, then Act 2, then Act 1 clears summed over both characters. Results are descriptive after selection.

On different openings from 123020000, collect fixed parent menus. Compare actors at identical states with and without graph logits. Use repeated paired continuations with a fixed continuation policy and report uncertainty, probability assigned to better low-probability actions and the value of the resulting distribution. Separate the stream used to identify a promising action from those used to verify it. Also test build and combat tower swaps on a subset of the evaluation starts to distinguish changes in drafting from combat. One initialization does not establish generality.
