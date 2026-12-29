# G83 | Four continuations per draft

Freeze before actor updates. G82 saved Boss positions and the retrospective draft panel informed this test. Neither panel supplies training labels.

* Same random network, shared classes, G82 training prefixes, 64 batches terminal J alone then 64 batches of joint PPO. Reuse verified self-play stage one and replay strict from initialization with checkpoint reads blocked. W-only uses terminal wins throughout.
* Enumerate every legal choice at selected menus. Use four paired streams per draft, one per other fork. PPO sees their mean. Rank terms require agreement of the two independent half-means. Keep each raw stream.
* Strict uses (J + W) / 2. Full adds 0.05 times a terminal indicator of clearing the draft's current Act 1 or 2 boss only on swept draft alternatives. No Act 3 bonus. Bare repeats full with graph off throughout. No policy labels, named card bonuses, deck size, skip or HP rewards.
* Compare strict to the prior strict two-stream model (same updates, more simulations), full to strict and bare. Assess graph removal and doubling at inference. Training and deployment effects are distinct.
* Test on 250 consecutive starts from each of 208100000, 208300000, 208500000, 208700000 per hero. Track full wins and Joy proxy wins first. If none, keep conditional metrics undefined. Report act clears, independent menu tests starting at 207700000 and historical boss diagnostics separately. No automatic deployment.
