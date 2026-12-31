# Scratch 108 · Combat feedback under fixed search

The two actors continue from the same self-trained step 128 as the archived control.
Keep its 24 batches, openings, graph, terminal JoyRM, PPO, all-legal forks, optimizer
steps, teacher samples, online search and inference settings. Do not initialize from
a champion. No human moves, card incentives, deck-size, skip or HP rewards.

Reproduce the fixed training archive byte for byte. At each battle attach observed
clear and realized chain, flow and reuse. Omit censored targets. Train a linear
state head on the final combat run token only during the 96 balanced replay steps
per batch. Add bounded advantage-weighted likelihood of the action sampled by our
own step-128 search. Compare control (ordinary replay), local (clear only) and
full (same plus realized resources). Measure prediction error on disjoint validation
battles, once at entry and across decisions. These predictions never enter action
inputs, search or terminal rewards. This is a paired test of feedback packages.
It cannot isolate the effect of the head from the actor term.

The extra loss is 0.25 times binary cross-entropy for clear plus 0.25 times the
mean soft-label BCE for three resource axes when enabled, and 0.25 times the
weighted negative log probability under the unassisted student. Weights are
proportional to exp(2 times clear residual plus, for full, twice the mean resource
residual), clipped to [0.25,4] then normalized to mean one over valid samples.
Use detached predictions. Do not interpret observational residuals as causal.

Use four untouched blocks starting at 264100000, 264300000, 264500000 and
264700000, each 250 consecutive A10 starts per hero. Report paired wins and
rule-positive wins first, Act 2 clear as the main progression diagnostic, Act 1
and fixed second-act encounters as secondary diagnostics. Evaluate independent
combat without search and graph scaling separately. Zero wins give no estimate
of the positive fraction among wins. Report all arms and keep the installed
advisor unchanged.
