# Scratch 94 · Does a better search teacher improve the student?

Start from the verified random-initialized two-tower learner with its 64-batch
J-only self-play prefix. Keep the same stage-two training schedule, optimizer,
J+W objective, graph, paired all-option forks, and 48 conditional transfer
updates per batch. Only training seeds and self-play are eligible. Do not
select checkpoints by outcomes. Evaluate at step 128.

The screening run used 128 other openings per character from 230000000,
with frozen Practice and changes to one search setting at a time. Width 10
had 32 boss clears versus 18 for width 4, pooling all acts. This is exploratory.
It does not show the network changes or that 10 is optimal.

* Practice is the width-4 trained control with successful fights for transfer.
* Wide uses ten within-turn continuations per action instead of four in
  assisted training. Keep three hidden worlds, four future turns, discount .65,
  and successful fights only. This increases simulation cost.
* Full uses Wide's search and includes lost fights for transfer. A search
  distribution can still be useful even when the fight was eventually lost.
  Keep reward, PPO and number of student updates fixed.
* Cross all three policies with widths 0, 4 and 10 at evaluation. Include
  pure-W scratch and the stage-one reference. Keep Full graph-off and 4x
  checks. Test separately on the previously held 512 fixed boss entrances.

Use A10 blocks 229100000 / 229300000 / 229500000 / 229700000 + 0..249,
each hero in each arm. Report W, W with J >= .70, that fraction among wins
(undefined without wins), act clears, card exposure, combat usage and paired
uncertainty. Compare Full vs Wide at width 10 and without search, Wide vs
Practice at equal width, and Full vs pure W at width 10. Report limitations
from one training seed, repeated use of the diagnostic panel, sparse final
victories and policy-dependent menus. A better early boss rate is not an
acceptance result. No card preferences, human action labels, or changes to
the live advisor.
