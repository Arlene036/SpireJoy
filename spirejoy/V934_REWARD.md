# V9.34 · Productive redraws across turns

The test changes one part of the terminal reward. Both towers and the comparison labels receive the same new scalar. The control is the [context-dependent ranking fit](V933_CONTEXT.md). Both runs use the same source parameters and Adam state, the same alternating batches, the same legal options and the same paired continuations. The entire reward is zero on a loss.

## Training-only evidence

In the [simulation archive](results/v934-profile.json) of two matched four-draw blocks, a turn can include an extra draw of a card instance that already contributed to an outcome on an earlier turn. Some of those turns fall outside the three-play chain criterion. Count each turn at most once. Exclude the 32 parents from the table. The 2,960 continuations share random streams and starting states.

| Character | Boss encounters on wins | Turns with a productive redraw | Of these, turns outside an existing chain | Original cap | Cap using full union |
|---|---:|---:|---:|---:|---:|
| Ironclad | 2,522 | 3,934 | 2,769 | 405 | 1,151 |
| Silent | 2,136 | 3,553 | 1,779 | 393 | 773 |

Giving the union all the weight would increase saturation from 798 to 1,924 of 4,658 fights. The experimental rule keeps half the original component and averages in the union for the other half. It retains the original upper bound and allows the same fights to reach it. This 50% mixture is a design choice.

## Evidence rule

The [implementation](v934_reuse.py) walks backward from confirmed hits after mitigation and block consumed during the turn. A play qualifies as productive if it settles one such outcome or reaches one through logged same-turn resource transfers. The extra credit requires all of the following.

* A productive play occurred on an earlier turn of this encounter.
* A different instance supplied a logged extra draw of that same instance. The new play occurs on the draw turn and the source is a traced parent.
* The redrawn play is productive again. A regular draw, another copy with the same name, cards simply held, and plays ending in unused resources earn no extra credit. Generation and exhaust clear the previous instance history.

The first and second plays may both be support plays. No preference depends on a name, a character or a card identity. The instance identifier only links observed events in one fight. Unresolved passive effects, earlier floors and ordinary draw cycles can still go uncredited.

For each complete Act III boss encounter, let $A$ be the set of [same-turn chain turns](V931_REWARD.md) and $D$ the set of qualifying redraw turns. Use the original duration $T$ and base score $s'$.

$$
C(X)=\min(1,4|X|/\max(1,T)),\qquad
s_{\mathrm{reuse}}=0.75s'+0.125 C(A)+0.125 C(A\cup D).
$$

A turn in both sets counts once in the union. The change relative to the control lies in $[0,0.125]$ per encounter. New events on an already credited turn cannot raise the score. Empty extra turns cannot improve the redraw component. A longer fight can still provide more chances to redraw. Report similar-duration comparisons separately.

$$
M=(s_{\mathrm{reuse},1}+s_{\mathrm{reuse},2})/2,\qquad R=0.2W+0.8WM.
$$

[Paired verification](results/v934-weights.json) checks all outcomes against the control and verifies the win indicators. Of 2,329 winning continuations, 1,696 receive higher scores. Only 12 of 569 non-tied pairs change direction. Both strategies keep all 370 legal options across 91 menus. These are training labels, not evaluation results.

## Evaluation

Freeze the fourth update. Compare win rates, unchanged common and chain scores, actual redraws, same-boss fights with equal turn counts, and relative motion on fixed menus. Keep original ranking targets separate from the relabeled comparisons. Measure all cards after freezing. Human evaluation and community pick rates stay outside fitting and selection. No direct credit for HP, skipping, deck size or a particular card.

After the control and its diagnostics finish, run from this directory

~~~bash
uv run --locked --with torch python -m pytest -q test_v934.py
uv run --locked python v934_profile.py
uv run --locked --with torch python -u v934_run.py
uv run --locked --with torch python v926_pairs.py --trial 34
uv run --locked --with torch python v928_audit.py --trial 34
uv run --locked --with torch python v928_margins.py --trial 34
uv run --locked --with torch python v928_after.py --trial 34
uv run --locked --with torch python v931_audit.py --trial 34
uv run --locked --with torch python v932_shift.py --trial 34
~~~

The final command also runs the [paired redraw audit](v934_audit.py). The actor, raw events, replay outputs and resumable checkpoints stay local.
