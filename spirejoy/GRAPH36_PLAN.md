# Scratch 36 · Can short-horizon combat outcomes help strict two-stage training?

Start all arms at the verified joy-only random-root pretraining export in runs/g35/fresh/step64. Use the same fixed graph and reset Adam at the phase boundary for every arm. No human decisions, imported policy weights or targets involving names, graph compliance, skips, deck size, remaining health or progression markers. J is the independent full-turn terminal rule score. W is full victory. No intervention in the live advisor.

Each arm gets 96 updates of data acquisition, eight starts per hero from 126100000 per batch, two sampled trajectories per start. At one sampled draft on each eligible first trajectory, execute all legal choices, including skip, with three continuations. Verify the first stream reproduces the factual choice. Each arm collects the same panels. Use independent policy stream 1 (zero-based) for single-stream training. Report actual branch counts. These are alternative policy draws, not independent world seeds.

- win uses W alone and prices the selected menu from one stream.
- joint uses (W + J)/2 and one stream.
- battle adds local battle-win PPO on sampled legal-action panels to joint. Keep the original weights of the three run losses in all arms.
- repeat keeps battle and uses all three draft streams for the action values.
- list keeps repeat and also fits the outcome distribution on the swept menus with nonconstant returns. Cross entropy to softmax(Q / 0.025) with coefficient 0.006. Q is the observed mean of (W + J)/2, including deaths. No typed bonus, no forced actions.

Test each policy on 1,000 held-out A10 openings per hero, two blocks of 500 each from 126303000 and 126901000. No retries or temperature changes. Count goal wins, high wins, linked productive clears, Act clears, average floor, J, factual sequences, graph effects, usage, and picks. Check deployment-free action calibration on independent matched forks. No model promotion based only on proxy score or cherry-picked openings. If no full victory, choose the arm with most Act 1 clears in aggregate (then highest J) as a research candidate only. Repeat that comparison against joint on new blocks from 126503000 and 126701000. Include a direct contrast for the list term. The arms share one training seed. A zero W makes the joint arm a continuation of joy-only learning.
