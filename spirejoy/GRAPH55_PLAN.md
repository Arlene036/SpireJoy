# Scratch 55 · Predict the next three fights

Compare random-start victory and two-stage PPO controls on the same held-out starts as an auxiliary experiment. Never use champion weights, human actions, named-card objectives, deck size, health, skipping or graph agreement as training targets. Keep JoyRM unchanged. Use no previous evaluation openings for training.

Sample one draft and one combat decision independently on each new self-play run. Try every legal action on paired continuation streams, including the observed action. Save full terminal returns and the outcomes of the next three fights, starting with the current fight for combat actions. Record whether the next unresolved boss falls and whether draw, chain and reuse lead to outcomes. Do not credit a boss already beaten. Use whole-menu exclusions for incomplete records. Keep train (150100000 + 0..639), fixed-menu holdout (150300000 + 0..159) and final test seeds separate.

Train both heroes and both towers on the same banks. Compare terminal-only return fitting, training with future outcome prediction, and adding intermediate outcomes to the action targets. The latter is explicitly auxiliary. Match initialization, batch order and optimizer budget. Evaluate the predictions against a constant and the action changes against matched continuation outcomes. Check dependence on the graph. Report planning and unassisted results separately.

A10 evaluation uses four blocks starting at 151100000, 151300000, 151500000 and 151700000 with 250 openings per block, per actor and hero. Report absolute victory and rule-proxy highlight counts. Keep all diagnostics separate from training and keep the live advisor untouched.
