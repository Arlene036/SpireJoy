# Scratch 110 · Choosing where to resume a run

## Design

Continue the same random-origin 152-batch dual tower from the standard replay arm. Reset the optimizers and use this actor as the KL reference. Preserve the same training budget of 24 further joint PPO batches per arm, 16 opening pairs per batch, 48 successful combat distillation steps and 96 historical replay updates. Use two heroes jointly. The independent terminal rule stays fixed. Exclude all human examples, names as selection preferences, health, size, skipping and graph agreement from the reward.

Use 24 fresh training openings per hero starting at 267100000. Keep 12 per hero from 267300000 separate for conditional evaluation. Stochastic prefix search uses the frozen self-trained parent and at most 96 attempts per opening. Prefer completed runs, then cleared bosses and floor, with terminal rule quality breaking ties. Reuse only legal prefixes. Count only the simulator's full win flag as a win. Report retries separately. Continue exploring the deepest few paths if needed to reach a final encounter. Freeze each chosen path before curriculum construction.

Control retains the historical restored states. Local and Full include new second- and third-act paths. Keep the two arms on the same set of combats and build prefixes. On the new paths, try every legal option at several menus of the same combat. Local uses a menu sampled without looking at the pilot outcomes. Full prioritizes menus where changing the action alters subsequent progress consistently across two trials. Use new random streams and enumerate legal choices again in the joint updates. No selected action is passed to the learner as a label. Record the realized number of branches, since menu sizes and suffix lengths may vary. Compare the share of training forks with differing combat outcomes against the uniform intervention.

## Evaluation

The primary outcome is Act 2 clear on fresh natural A10 starts, Full versus Local. Use the same 1,000 independent starts per hero per arm in four blocks from 268100000, 268300000, 268500000 and 268700000. Also measure independent combat play without search, held suffix progress, stage-one and mixed returns, card uptake and use, the graph's effect on identical menus and card-order agreement without the graph. Preserve a paired pure-win baseline, the original two-stage parent and the batch-152 checkpoint. Report run wins and rule-proxy joyful wins separately from any qualitative human evidence. Keep the live advisor unchanged.
