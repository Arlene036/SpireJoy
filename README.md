# SpireJoy · Scratch 127

An offline A10 research policy for Ironclad and Silent. The two heroes share one Transformer with specialized build and combat blocks. A directed graph reweights candidate cards. A separate rule model scores observed outcomes after play.

**No policy cleared a full run in 12,000 paired A10 attempts.** Joint cleared Act 2 in 13 of 1,000 Ironclad games and 3 of 1,000 Silent games. The matched progress arm cleared it in 16 and 4. The Silent effect score recovered from 0.2821 under trajectory credit to 0.2898 with post-pick credit. Its difference versus the common parent was +0.00075 (paired 95% interval −0.0043 to +0.0057). Neither hero showed a clear advantage over the matched progress arm.

At 256 independent menus, removing the graph changed 95 recommendations and quadrupling its weight changed 19. Updating the policy changed ten at fixed graph weight. Switching from progress to effect-weighted draft credit changed four. In the training sweeps, 51 of 60 successful continuations came from one original opening. All continuation tests are separate from the full-run results.

[Study and limitations](spirejoy/GRAPH127.md) · [Training](spirejoy/results/graph127-training.json) · [Terminal scoring](spirejoy/joyrm/post127.py) · [Paired runs](spirejoy/results/graph127.json) · [Menu transfer](spirejoy/results/graph127-transfer.json) · [Repeatability](spirejoy/results/graph127-signal.json)

## Policy

~~~text
One bracket = one token. Build and Combat are separate decision snapshots.

 BUILD   [Run] [Boss] [Deck pool] [Relic pool] [Deck card × count] [Relic]
         [Deck card+] [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT  [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
         [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE  [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 State includes hero, act and contextual resources.
 Card tokens carry entity ID, location and available state such as upgrades.
 Take tokens also receive the matching deck multiplicity divided by five.

        Section + ID + categorical embeddings + optional pooled IDs
                                     +
        210 numeric fields and 48 static features per token
                   symlog → Linear(48) → SiLU → Linear(32)
                                     │
                  [x0] [x1] [x2] ... [xn]   width 32
                                     │
                   Shared Transformer block 1
                       ╱                           ╲
          Build Transformer block 2B       Combat Transformer block 2C
                       │                           │
                    RMSNorm                     RMSNorm
                       │                           │
         Score each legal build option     Score each legal combat action
               ╱             ╲                     │
        Take mass, skip    Rank cards        Search offset
              │            + graph bias            │
              │            softmax(T=.35)       softmax(T=.30)
              ╰──────────────┘                     │
            [P(A)] [P(B+)] [P(C)] [P(skip)]     [P(X)] [P(Y)] ...

 EACH BLOCK   U = RMSNorm(X)           Q = UWq    K = UWk    V = UWv
              Y = X + SelfAttention(Q,K,V)         two heads of width 16
              H = Y + SwiGLU(RMSNorm(Y))           32 → 80 → 32
 EACH HEAD    one logit per action, using the option, state and action kind
              score = wᵀ SiLU(Wo h_option + Ws h_state + Wk e_kind + b) + c

 MAP         [Run] [Boss] [Deck cards ...] [Relics ...] [Route A] [Route B]
 CAMP        [Run] [Boss] [Deck cards ...] [Relics ...] [Rest] [Smith] ...
               └─ Copy of the build encoder, blocks 1 + 2B and action head
                  Rank each legal option with paired simulated outcomes
                  Freeze this copy during joint updates on other decisions

 DRAFT LOSS     [Shared state before this pick]
                   [A]       [B+]       [C]        [Skip]
                    │          │         │            │
                 Three matched continuations per legal option
                    │          │         │            │
                  Independent terminal rule model on future battles
                     [Next]     [Next three]    [Pass and win]
                               30% + 40% + 30%
                          Value of each legal option
                            minus menu expectation
                                     │
                     Exact sum of clipped action losses
                                     │
             25% draft + 50% combat + 15% other + 10% fork KL
~~~

Each candidate is an action token. The model predicts the total probability of taking a card. Within that mass it ranks the cards using logits plus 1.2 times gap and 0.8 times supply from the graph, at temperature 0.35. Turning off these terms leaves skip probability intact at that decision. The graph targets v0.115.0, the simulator v0.111.0. Unmapped links contribute no bonus. Combat inference uses sampled search and temperature 0.30. Route and camp decisions use a frozen self-trained policy.

## Training

Initialization uses the project's [random seed audit](spirejoy/results/graph103-origin.json) and [two-stage checkpoints](spirejoy/results/graph124-lineage.json). There are no externally trained policy weights or human action labels. The binary control uses 128 batches of win-only reward. Practice uses 64 batches with $J/2$ followed by 64 batches with $(J+W)/2$. A win sets $W=1$. The full-run score $J$ averages normalized burst (35%), linked outcomes (30%), effective draw (20%) and instance reuse (15%) across battles. None of the initial 64 batches contained a win. The binary control received fewer optimizer updates. The difference between these recipes cannot isolate the effect of delaying the win reward.

The parent continues the two-stage policy through self-play. Legacy uses a common trajectory advantage for all decisions. Survival and joint start at that same parent and share the combat and other build objectives. For each draft menu they evaluate every legal option on three matched streams. The survival target weights the next clear, mean of the next three clears and a stage/full victory term by 30%, 40% and 30%. Joint scales these terms by $(1+J_{window})/2$ using individual battle scores for near windows and the post-pick mean for the long window. The menu advantage subtracts the old policy's expected value. The clipped policy loss sums over the legal actions. The graph, skip rate, deck size, remaining HP and card identities earn no direct reward.

## Fresh A10 starts

Six actors share the same 1,000 openings per hero. A proxy joy win requires a full win and $J \ge 0.70$. A dash indicates an undefined ratio. Streak is a separate four-battle diagnostic. Human preference remains unmeasured.

| Hero | Policy | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | J | Streak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 87 | 6 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1861 | 0.0748 |
| Ironclad | practice | 152 | 25 | 5 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2305 | 0.1035 |
| Ironclad | parent | 232 | 61 | 9 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2466 | 0.1219 |
| Ironclad | legacy | 232 | 51 | 16 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2444 | 0.1217 |
| Ironclad | survival | 227 | 57 | 16 | 9 | 0/1,000 | 0.0% | — | 0.0% | 0.2467 | 0.1231 |
| Ironclad | joint | 224 | 53 | 13 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2464 | 0.1220 |
| Silent | binary | 43 | 2 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2181 | 0.0802 |
| Silent | practice | 77 | 6 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2800 | 0.1096 |
| Silent | parent | 143 | 12 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2890 | 0.1249 |
| Silent | legacy | 154 | 17 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2821 | 0.1233 |
| Silent | survival | 144 | 19 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2880 | 0.1262 |
| Silent | joint | 140 | 21 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2898 | 0.1254 |

## Card choices

Picks divided by offers. The [community reference](spirejoy/V8_FORK_RESULTS.md) covers standard solo A10 runs on v0.111.0. Survival affects the menus a policy sees. These figures are evaluation only.

| Reward menu | Community | binary | practice | parent | legacy | survival | joint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 37.3% (78/209) | 56.0% (140/250) | 51.5% (139/270) | 45.9% (118/257) | 48.5% (126/260) | 49.8% (132/265) |
| Ironclad · Juggling | 11.1% (1571/14151) | 23.4% (45/192) | 21.1% (52/246) | 21.1% (51/242) | 19.8% (49/248) | 20.3% (52/256) | 19.6% (51/260) |
| Ironclad · Stoke | 49.7% (2782/5602) | 38.5% (10/26) | 18.4% (7/38) | 21.4% (12/56) | 21.8% (12/55) | 25.0% (15/60) | 20.8% (11/53) |
| Ironclad · Thrash | 39.7% (2213/5572) | 8.7% (2/23) | 30.4% (14/46) | 33.3% (15/45) | 24.6% (14/57) | 30.9% (21/68) | 34.9% (22/63) |
| Ironclad · Skip | — | 23.4% (1526/6514) | 8.6% (657/7651) | 6.5% (544/8406) | 7.4% (622/8432) | 7.4% (627/8504) | 7.4% (625/8450) |
| Silent · Acrobatics | 45.0% (4977/11060) | 33.1% (59/178) | 47.2% (93/197) | 47.4% (99/209) | 41.2% (87/211) | 42.5% (94/221) | 42.9% (96/224) |
| Silent · Adrenaline | 76.0% (3707/4877) | 33.3% (5/15) | 54.8% (17/31) | 38.2% (13/34) | 46.9% (15/32) | 45.5% (15/33) | 34.4% (11/32) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 50.0% (11/22) | 62.5% (15/24) | 30.3% (10/33) | 33.3% (13/39) | 35.3% (12/34) | 31.4% (11/35) |
| Silent · Envenom | 28.1% (1372/4886) | 57.1% (12/21) | 47.4% (9/19) | 61.0% (25/41) | 51.4% (19/37) | 48.6% (17/35) | 50.0% (18/36) |
| Silent · Grand Finale | 3.7% (183/4907) | 22.7% (5/22) | 25.8% (8/31) | 27.8% (10/36) | 30.8% (12/39) | 29.3% (12/41) | 27.9% (12/43) |
| Silent · Master Planner | 15.2% (736/4847) | 23.8% (5/21) | 39.1% (9/23) | 32.7% (18/55) | 31.7% (13/41) | 32.5% (13/40) | 25.0% (10/40) |
| Silent · Prepared | 37.7% (12205/32390) | 35.4% (197/557) | 59.9% (363/606) | 47.8% (308/645) | 46.5% (296/637) | 49.5% (322/650) | 50.9% (327/642) |
| Silent · Skip | — | 24.6% (1463/5938) | 6.1% (398/6503) | 7.7% (558/7202) | 10.2% (748/7348) | 9.6% (705/7324) | 9.5% (696/7291) |

## Local verification

Run under `spirejoy/` with local roll122 and roll122salt binaries, self-trained checkpoints, archived battle entries and menus. GitHub contains code and aggregate results. The local Apple Silicon package includes all six policies and a replay runner. The live advisor remains unchanged.

~~~sh
uv run --locked python g127_bank.py 7
uv run --locked python g127_panel.py 2
uv run --locked --with torch python g127_train.py
uv run --locked python g127_play.py 5 binary practice parent legacy joint survival
uv run --locked python g127_events.py 2 binary practice parent legacy joint survival report
uv run --locked --with torch python g127_grade.py 4
uv run --locked python g127_recheck.py 2
for step in signal transfer examples audit report release
do
  uv run --locked --with torch python "g127_${step}.py"
done
~~~
