# Scratch 37 · Combat practice inside phase two

Start from Scratch 36 Joint after strictly joy-only pretraining and terminal-only joint training. Use neither the assisted variants nor any author-trained actors. Verify the lineage. Keep the graph fixed, temperature one, no cards, human actions, HP, deck size, or skipping in any target. All A10 starts are new. No change to the live game.

Each of four arms gets 160 batches of 16 natural runs. Use four starts per hero per batch from 127100000, two action streams per opening. At one sampled eligible draft on the first stream of each opening, run each legal option, including skip, on three policy streams. Price on the three-return average. Confirm factual replay. Withhold the complete menu on any capped alternative. Reject capped natural runs. Local legal-action panels compare fight wins. Each elite and boss gets four combat attempts from its first decision, one factual and three resampled. Only the original attempt affects the main run. Count mixed outcomes. Arm names reflect targets, all arms collect the same types of evidence.

- win uses only full victory W.
- joint uses (J + W)/2 with the frozen full-window rule model. No progression or practice losses.
- drill adds local fight PPO with weight .35 and elite/boss trajectory PPO with weight .30 using leave-one-out combat win advantage. The terminal score stays the same.
- course uses drill and adds temporary intermediate goals to the terminal return, .50 min(won combats / 10, 1) + .25 min(cleared acts, 2). Full weight for 96 batches then linear decay to zero over the next 48, final 16 batches unchanged joint reward. No progress in J. Report this as an assisted variant.

Use the last export only. Check action agreement, natural and fork breakthroughs, timing and cold-start fight transfer. Evaluate 1,000 new openings per hero per arm from two blocks of 500. Use the same seeds, no retries. Hold out another 1,000 per hero for confirmation. Prioritize full wins, then Act 2 clears, then Act 1 clears, then full J on the main set for the offline research package. Confirm against the victory and strictly joint controls, including the drill/course comparison. Report terminal J, realized play, community distributions and graph diagnostics. A policy failing to win cannot be promoted. Selection and uncertainty use one training initialization.
