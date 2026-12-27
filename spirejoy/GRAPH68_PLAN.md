# Scratch 68 preregistration

Keep the self-trained 64 batches from Scratch 66 (including Adam moments), all new A10 openings, equal amounts of both heroes. No imported champions, demonstrations, pretrained teachers or game assistant updates. Pretrain on J/2 alone, then 96 matched batches on (W+J)/2 with the original restart curriculum, all-option forks, combat-only menu auxiliary, and Scratch 67 spread penalty during tuning. Keep W-only both phases as the reward control. All adaptation uses simulations. Each iteration updates both towers.

Select robust using only the five-way 128-opening per hero screen on a different scratch actor. Against six one-turn trials per sampled world, keep the best of four initial trials, append up to two turns at discount .65 and cap each option's suffix adjustment around the option median at ±54. Three worlds each. Equal maximum turn slots, not equal runtime. Never inspect the real hidden draw order to choose a move.

- full and wide share the same step 64 tensors and optimizer. Train with robust and wide respectively. Cross their inference settings without updates.
- win uses the W-only step 64 state and trains with robust. bare uses the graph-free step 64 state and trains with robust. Also disable and quadruple graph weights for the frozen full model.
- Final A10 blocks begin at 177100000, 177300000, 177500000 and 177700000. Use 250 consecutive starts each per hero. Public test statistics never select a checkpoint. No restart wins counted in evaluation.
- Outcomes are W, rule-qualified victories per start and per win (undefined for zero wins), act clears, floor, realized JoyRM and per-offer pick rates. Report paired uncertainty by start. Use fixed-menu replays for mechanism checks, never training. Human play and community rates are references only.
