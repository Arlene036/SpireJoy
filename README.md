# SpireJoy V8-B

**One policy learns deck construction and combat together.** The pilot starts from Instinct, shares three Transformer blocks and trains a separate fourth block for each decision type. Ironclad and Silent share every parameter for the same type of decision.

[Run locally](spirejoy/README.md) · [Architecture and design review in Chinese](spirejoy/V8_REVIEW.md) · [Model](spirejoy/v8_model.py) · [PPO](spirejoy/v8_train.py) · [Evaluation](spirejoy/v8_eval.py) · [Results](spirejoy/results/v8b-pilot.json)

## What the pilot showed

The two towers train and export correctly. The agent still rarely explores actions that its starting policy considers unlikely. In four training menus offering Master Planner, the highest probability assigned to taking it was **0.000206%**. Neither Master Planner nor Corrosive Wave was picked or actively played in the training panel. This run provides no evidence of mastery of those interactions.

## Paired Ascension 10 evaluation

The two policies each played the same 16 held-out starts per character with greedy actions. Ironclad gained one win and lost none. Silent gained none and lost two. These small panels only test a single checkpoint. They cannot establish a general improvement.

| Character | Policy | Wins / starts | Highlights / wins | Highlights / starts | Mean winning deck size | Skips / reward menus |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Instinct | 14/16 (87.5%) | 6/14 (42.9%) | 6/16 (37.5%) | 33.86 | 92/389 (23.7%) |
| Ironclad | V8-B | 15/16 (93.8%) | 8/15 (53.3%) | 8/16 (50.0%) | 33.27 | 98/389 (25.2%) |
| Silent | Instinct | 15/16 (93.8%) | 10/15 (66.7%) | 10/16 (62.5%) | 37.13 | 75/373 (20.1%) |
| Silent | V8-B | 13/16 (81.2%) | 9/13 (69.2%) | 9/16 (56.2%) | 37.31 | 73/367 (19.9%) |

A [highlight](spirejoy/metrics.py) is an automated flag for a burst, fast finish, long chain or exhaust sequence against a late boss. Decision snapshots can miss a final hit. The flag has no role in the training objective. **Human enjoyment and learnability remain unmeasured.** Silent illustrates why both denominators matter. Highlights per win rose while highlights per start fell.

## Network and optimization

```text
     PUBLIC BUILD TOKENS                    PUBLIC COMBAT TOKENS
 [Run] [Boss] [Deck] [Relics]           [Run] [Player] [Enemies]
 [Map] [Shop] [Offers] [Skip]           [Hand] [Piles] [Legal actions]
                └──────────────────┬──────────────────┘
                  Shared 256-dimensional embedding
                    ┌──────────────────────────┐
                    │ RMSNorm → Self-attention │
                    │ 4 heads × 64 → Add       │ × 3
                    │ RMSNorm → SwiGLU → Add   │
                    └──────────────┬───────────┘
                          Route by decision
                  ┌────────────────┴────────────────┐
            Build block 4B                    Combat block 4C
              Final norm                        Final norm
              ┌─────┴─────┐                     ┌─────┴─────┐
            Policy      Value                 Policy      Value
           π(build)    V(build)              π(combat)   V(combat)
```

Each state is a set of public tokens. Content IDs, categories and section embeddings combine with a numerical projection of 210 continuous fields and 48 static prior features. The policy head reads an action representative, the state token and the action kind. Each sigmoid value head reads its own state token.

The 5,907,460-parameter network initialized from the v0.111.0 all-character policy. The two critics warmed up on 24 separate runs. The learner then made two full-batch PPO updates on 32 complete runs. The only reward was a terminal win. Remaining HP, deck size, skips, individual cards, community choices and human ratings carry no reward. Each character and tower pair contributes one quarter of the loss.

The full design includes proposed mechanism tags, history, plan transfer and event prediction. These extensions are disabled in this control. The [draft tags](spirejoy/v8_archetypes.tsv) come from a different game build and are available only for offline review.

| Training states | Decisions | Initial top-action mismatches | Top-action changes after PPO |
|---|---:|---:|---:|
| Ironclad build | 1,317 | 0 | 3 |
| Ironclad combat | 9,626 | 0 | 12 |
| Silent build | 1,122 | 0 | 1 |
| Silent combat | 12,679 | 0 | 25 |

The Rust sampler and PyTorch learner agreed on all initial top actions. After training, 41 of 24,744 top actions changed on these same states. Most changes were in combat. The four out-of-combat changes can include routing, purchases and other choices.

## Picks when offered

| Character | Card | Instinct | V8-B | Community |
|---|---|---:|---:|---:|
| Ironclad | Bloodletting | 2/7 (28.6%) | 2/6 (33.3%) | 7557/13184 (57.3%) |
| Ironclad | Juggling | 0/10 (0.0%) | 0/10 (0.0%) | 1571/14151 (11.1%) |
| Ironclad | Stoke | 5/6 (83.3%) | 6/8 (75.0%) | 2782/5602 (49.7%) |
| Ironclad | Thrash | 1/6 (16.7%) | 1/6 (16.7%) | 2213/5572 (39.7%) |
| Silent | Acrobatics | 7/11 (63.6%) | 6/11 (54.5%) | 4977/11060 (45.0%) |
| Silent | Adrenaline | 4/4 (100.0%) | 3/3 (100.0%) | 3707/4877 (76.0%) |
| Silent | Corrosive Wave | 0/4 (0.0%) | 0/4 (0.0%) | 617/4748 (13.0%) |
| Silent | Envenom | 1/3 (33.3%) | 1/4 (25.0%) | 1372/4886 (28.1%) |
| Silent | Grand Finale | 0/3 (0.0%) | 0/2 (0.0%) | 183/4907 (3.7%) |
| Silent | Master Planner | 0/4 (0.0%) | 0/4 (0.0%) | 736/4847 (15.2%) |
| Silent | Prepared | 12/30 (40.0%) | 13/31 (41.9%) | 12205/32390 (37.7%) |

[Full card table](spirejoy/results/v8b-pilot.csv) · [Community aggregation](spirejoy/community_eval.py)

The community reference uses the existing [Spire Codex](https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz) aggregate from 30,624 Ironclad and 25,772 Silent standard solo A10 runs on v0.111.0. It counts non-shop offers. Simulated counts use reward menus with duplicate offers collapsed by card name. Survival, route changes and upload selection affect these comparisons. Individual cards are inspected only after training.

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
