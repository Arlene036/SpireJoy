# Exploratory reward comparison

After seeing the ordinary control's training forks and the initial control runs, I observed that in 7 of 36 combat menus where some moves cleared the fight and others lost, the highest combined return belonged to a losing move. Each combat arm had one sampled continuation. The effect may include variance. The original comparisons in GRAPH105_PLAN.md stay fixed.

Train one additional actor from the same self-trained batch 128, with exactly the same restart menu, search settings, policy streams and updates as the ordered curriculum. For these 24 extra batches only, replace the joy term by the sum of original JoyRM fight scores on cleared encounters divided by a fixed 28, capped at 1. The divisor is a scale assumption for a long run. Continue to apply the same run win term. No immediate reward, direct points for a fight, chosen card, HP or deck size. Count how many comparable same-state combat rankings switch. This can favor routes with many fights and change the scale of early advantages. It tests the joint effect of removing dilution and excluding failed battles.

Use the original mean score and the unchanged threshold for evaluation, and keep these findings exploratory since the test panel is shared. Evaluate with and without tactical search. Never promote the winning setting from this comparison directly to the game.
