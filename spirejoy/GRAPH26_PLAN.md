# Scratch 26 · Can a joy-only warm start help an untrained agent?

Train a small Transformer on standard A10 from deterministic random initialization. Use the public game encoder, static numerical content features, and a graph of card relationships. No trained policy, value estimates, graph adapter weights, policy replay, win calibrations or preferences from other players enter the trainer. All training runs begin on floor one. The pilot uses one initialization and 64-bit environment seeds.

Train three arms with identical initial tensors, 32 updates, eight openings per hero per update and two self-play streams for each opening. Both heroes share the learner. Use distinct training and test openings. The two-step integration check reuses early training openings and is excluded from evaluation. Preserve policy and Adam state across the phase switch.

1. Two stages. Optimize J on updates 1–16, then (W + J) / 2 on 17–32.
2. Joint throughout. Optimize (W + J) / 2 on all updates.
3. Victory throughout. Optimize W on all updates. If all rewards in an update are zero, record the lack of signal and skip the update.

W denotes full-run victory. J is outcome-blind, with one terminal payment averaged across observed fights including the final loss. Use effective burst, productive resource chains, use of additional draws and productive reuse. Zero battles score zero. No card-specific objective or direct bonus for length, HP, skipping, deck size or matching the graph. Use paired same-start return differences for clipped PPO. Stage two has no direct victory contrast until some complete runs win. Track whether this occurs.

Compare the initial policy, the stage-one policy, both completed objectives and the victory control on the same 1,000 fresh A10 seeds per hero (116303000–116303499 and 116901000–116901499). Sample from each policy using the same stream id. Reuse evaluations only for byte-identical exports. Report floor, wins, independently measured Pulse highlights on wins, component scores and picks. No wins means the conditional highlight fraction is undefined. Historical strong-policy scores are context only. This sample cannot establish that the training order works at scale.
