# Scratch 28 · Paired combat interventions

## Question and controls

Can practicing multiple legal actions at the same combat state during fine-tuning improve end-to-end play, without asking the behavior policy to mimic another player? Start all arms from the frozen identity of the Scratch 27 strong training endpoint. Both towers descend from the same random initialization and joy-only warmup. Keep the fixed graph readout (1.2 forward gap and 0.8 reverse support) constant. No author weights, human actions, individual card bonuses, health, skip or size rewards. No change to the live game.

Use the primary comparison between combat practice and a strict long-horizon control. A third arm receives whole-run victory only. Generate matched trajectories in all arms including combat and draft branches. The controls never learn from the combat panel. No test-time search.

## Data and objectives

- 64 batches of 32 natural A10 runs per arm. Both characters, eight new openings and two sampling streams per character in each batch. Use 118100000–118100511. Keep the same partial roster of full-draft sweeps as the previous study. Each legal action including skip is tried at sampled menus.
- Reservoir-sample one multichoice combat decision within each of the last two eligible battles. Rerun the continuation of every legal action through that battle's end with the same post-decision sampling stream. Check that the factual action reproduces both the event log and battle boundary. This panel overrepresents late failures and is an auxiliary training distribution.
- Continue to optimize (J27 + full win)/2 at episode end for both primary arms. Only the combat-practice arm adds a local policy-gradient term for 48 batches. Use 45% fight completion, 35% effective outgoing player damage and incoming damage actually blocked in the remainder of the sampled turn (sum capped at 40 and divided by 40), and 20% fight J27. These scores are computed after the rollout and never enter inference. During practice take 35% of the update weight from the ordinary combat term for this auxiliary loss (0.35 of the entire update, leaving 0.20 ordinary combat). Retain build weights 0.30 and 0.15. For the last 16 batches restore the unmodified joint objective. Preserve Adam between phases.
- Compare final actors, the practice midpoint and win-only control on two fresh blocks of 500 A10 openings per character starting at 118303000 and 118901000. Use stream 41. Use matched CIs over evaluation starts only. Report full wins, fixed Pulse highlights, act clears, mean floor and J27. Compare local choice on a shared panel. Report graph ablation on the first 64 starts of each block per hero. Treat the study as exploratory, with one initialization.
