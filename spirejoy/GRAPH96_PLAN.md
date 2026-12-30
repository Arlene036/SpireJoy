# Scratch 96 · Does the order of late-game practice transfer?

The two policies start from the same verified self-trained, random-initialized
Joy-only checkpoint and Adam state at step 64. Run 64 more joint batches of
terminal W+J with the Practice optimizer and its own assisted combat targets.
Freeze JoyRM, graph bias, search, temperatures and PPO. No author weights,
human actions, named-card, HP, deck-size or skip rewards.

Use only training-bank openings. Extend the deepest 64 Act 2 starts per hero
with up to 96 suffix attempts each under our scratch Practice actor. Keep
real prefixes ranked by win, act and floor. No imitation of prefix actions.
Replace two restored draft and one combat slot per hero per batch. Per opening
use the last two draft decisions and a late combat decision. Fork all legal
options. The other five slots stay fixed. Prioritize later positions first
in Full. Mixed permutes the same triplets within the same assisted/raw
exposure strata. Fix paired rollout streams by training step and slot.
Compare with Practice on its original curriculum as a secondary control.
Position determines start order, never the reward. Count suffix wins and
variable menus separately from unassisted starts.

Evaluate 1,000 new paired starts per hero and policy from floor one at A10,
plus held boss diagnostics, raw-policy controls, common draft panels and
graph-off and quadrupled soft bias for Full. Primary endpoints are wins and
wins with proxy J >= 0.70 per start. Conditional proxy fraction is undefined
without wins. If signal is sparse report Act 1 and 2 completion and paired
differences. A single training initialization limits causal claims.
