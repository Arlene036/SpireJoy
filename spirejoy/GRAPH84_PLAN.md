# Scratch 84 · Learning from all legal continuations

Freeze before training. Start two new actors from random weights with weight reads disabled.
Reuse Scratch 83's Strict and Win controls on fresh paired openings. Keep the
same schedule, temperatures, combat search and 64 + 64 updates of 32 episodes.
No author policy, human labels, ID preferences, skip, health or deck-length bonus.

* Pretrain with terminal J/2 including losses. Fine-tune with (J+W)/2.
* Full adds a raw draft cross-entropy to Strict in stage two only. For each swept
  draft use mean terminal return over the three alternate streams per option,
  excluding the stream that selected the menu. Target temperature 0.015, student
  temperature 1, weight 0.08. Include all current menus and a uniform sample of up to
  22 old menus per batch. Tie-only menus supply no auxiliary gradient.
  No graph offset in this term. PPO still uses the exact sampling distribution.
* Bare zeros graph weights throughout. Off and Control disable the graph only at
  inference for Full and Strict. Boost multiplies the Full graph offset by four.
  Cold and Sharpen change only combat temperature for Full and Strict.
* Main test uses 250 starts per block at 210100000, 210300000, 210500000, 210700000
  per hero. Compare Full against Strict for the treatment, Win for the product goal.
  Report clear rate, proxy-positive wins per start and conditional on winning,
  show missing denominators. First boss clears and terminal J are diagnostics.
* Separately evaluate the two raw policies on shared Full menus from new starts
  at 209700000. Use paired alternate continuations and report choice changes,
  expected return, skip and rank. These are local fixed-continuation tests.
  No selection on graph disagreement. Report failures as well as improvements.
* Keep all game-facing defaults intact.
