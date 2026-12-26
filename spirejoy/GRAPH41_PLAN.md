# Scratch 41 | A matched combat curriculum after joy-only pretraining

Freeze the Scratch 40 random initialization (401729), static rules, graph, natural opening schedule, two policy streams and single all-action draft sweep protocol. Replay the first 64 updates and check every exported model, every update statistic and the last tensor state before saving Adam moments. No external policy or human actions.

Compare 128 fine-tuning updates of 32 natural games each.

* **Strict** reuses the validated unassisted run from the identical root and schedule.
* **Fade** adds temporary fight-level practice and a progress signal to fine-tuning. Use full strength for updates 1–64, fade linearly on 65–96, then use only the original joint objective for 97–128.
* **Hold** shares the first 64 assisted updates including optimizer state and retains practice at full strength through update 128.

For assisted updates add a capped encounter milestone term from g37_credit to the paired terminal return and to all draft alternatives. Add separate PPO terms for legal combat options scored by clearing that fight and four paired samples of each elite or boss. In a set of four losses only, use the bounded effective damage fallback of hard35. No health, deck size, card preference, skip or graph agreement bonus. Practice has extra compute and interactions. Compare end-to-end recipes, not sample efficiency or isolated effects of each auxiliary.

Evaluate the unaltered terminal scorer on four disjoint 500-opening ranges beginning at 131303000, 131901000, 131503000 and 131701000 per hero, all arms including pure victory and the joy-only midpoint. Report full wins and rule-proxy joyful wins first. If no wins, the conditional fraction is undefined. Track Act 1, floor, resources, repeat use, skips, matched menu graph sensitivity and played cards as diagnostics only. Keep the game advisor untouched.
