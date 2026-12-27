# Scratch 67 | delayed victory and saturation

Lock before new training. The archival tower exchange is exploratory. Compare both exported
tower snapshots (including their encoder) on the disclosed G66 seeds, checking 16 diagonal
replays. Only test new arms on 175{1,3,5,7}00000 + 0..249 for each character on A10.
Use no testing outcomes for checkpoint selection.

Use one random initialization. Keep the 160 batches of 16 paired starts, but exchange every
odd zero-based batch below 64 with batches 64..95 in order. This puts some attainable terminal
wins into the first phase so timing can actually matter. Replay prefixes are from scratch
actors only. Apply the same training streams by new batch position across arms.

* full uses J/2 for 64 batches and (J+W)/2 for 96, carrying Adam forward.
* joint uses (J+W)/2 throughout. win uses only W. bare uses full with the graph zeroed.
* free repeats full without the new regularizer. base is the full step-64 checkpoint.
* off, boost are inference-only graph changes to full, zero and four times respectively.

Penalize the squared excess of max minus min legal neural logits over 2 in forked
drafts and 4 in combat, with coefficient 0.01 inside each existing domain average.
Exclude the fixed search and graph bias. No pressure to take or skip any given option.
Use the original PPO, all-legal menu estimator, combat auxiliary and no update on
batches missing outcome variation. No author weights, human decisions or ratings,
card bonuses, deck-size targets or remaining-HP rewards.

Primary contrast full vs joint on paired wins, plus W-only reference and frozen Pulse
highlights per start and per win (undefined with no wins). Report intermediate progress,
notably act 1, as diagnostic. Check fork coverage, observed W differences before
suppression, optimization consistency, draft odds and graph use. All panels exploratory.
Do not deploy.
