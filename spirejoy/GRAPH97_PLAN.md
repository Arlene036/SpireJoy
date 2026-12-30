# Scratch 97 · Can better decisions before fights help joint learning?

Use the self-trained Practice model to branch at route and camp decisions in
training-bank games. Keep all legal actions in each selected menu. Use three
paired continuations per option with the same masked combat search. Retain
real losses. Reject a whole menu on a simulator turn cap. Neither HP, deck size,
room type, card identity, graph adherence nor human actions are training targets.
Hero, opening and exact public decision are fixed before the fork.

Hold out 128 menus per hero and decision type from this additional supervision.
Use disjoint openings for the 768 route and 384 camp training menus per hero.
Compare ranking on terminal (J + W)/2 alone to an auxiliary prediction of
whether the current act was cleared on the same continuations. Train on
simulated outcomes only. Check how often the outcome changes across options
and whether the two objectives select similar actions. Keep the policy's
terminal reward and the stage-one Joy-only objective unchanged.

Evaluate on new A10 starts from floor one, 1,000 per hero per configuration.
Compare with scratch binary and Practice, measure graph dependence separately
and inspect the incidence of failed elite fights, actual combat interactions,
full wins and rule-based joy wins (win and J >= 0.70). No early exit exclusion,
no restored positions in this test, no deployment. Report negative results.
