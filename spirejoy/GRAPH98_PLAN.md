# Scratch 98 · Duplicate awareness and combat transfer

Use the self-trained joint checkpoint at batch 128. No author weights or player
actions. Keep JoyRM and the terminal objective unchanged. No bonuses for
card names, graph agreement, room types, deck size, skipping or remaining HP.

Train four arms with the same 24-batch joint schedule and streams as Scratch 97.
All four freeze terminal-only navigation. Terminal leaves the original duplicate
count unchanged. Fixed repairs that field in all sampled card rewards before
inference, storage and PPO. Early and Full start with the same repair and add the
same number of combat-only practice steps, using Act 1 or Act 2 respectively.
Compare with the existing Bridge and the win-only baseline on fresh starts.

For practice, pair actual Act 1 and Act 2 decisions from the same scratch runs.
Use three distinct decisions per act, three paired continuations of every legal
action, 72 training and 24 held-out openings per character. No action or outcome
filters in selection. Exclude capped streams. Rank actions by a combination of
winning the current fight and realized JoyRM evidence from that fight.
Holdout separates this intervention only. Test independently from floor one.

Measure 1,000 A10 starts per character per arm. Report complete victories, proxy
joy wins (victory with J >= .70), first and second act progression, distribution
of choices and combat receipts. Check graph removal and amplification, turn off
search, verify PPO replay and intervene on deck/relic tokens. Do not deploy.
