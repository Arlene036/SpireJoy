"""Evaluation only. Replay every legal continuation at the next same-turn choice."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from g26_eval import STREAM, encode
from g30_build import BUILD, TARGET
from g30_eval import ARMS, POLICIES, lock, read, review
from g30_rollout import panel
from joyrm.scratch27 import fight
from joyrm.settled30 import credit, scalar, trace
from v8_collect import digest

BIN = BUILD / "target/release/examples/follow30"


def build():
    text = TARGET.read_text()
    a = text.index("if self.entries.last().is_none_or")
    b = text.index("let b = &path.history.fights[&view.fight];", a)
    # This test-only observer has no PPO writer and never changes the factual policy.
    text = (
        text[:a]
        + """
        let event = std::env::var("SPIRE_CHECK_EVENT").unwrap();
        let fired = path.history.fights[&view.fight]["events"].as_array().unwrap().iter().rev()
            .take_while(|row|row[1][0]==view.turn)
            .any(|row|row[1][3][0]=="power" && row[1][3][1]== event && row[1][3][3]==true);
        if let Ok(windows)=std::env::var("SPIRE_BEFORE30"){
            if fired || !windows.contains(&format!(";{}-{};",view.fight,view.turn)){return;}
        }else if !fired || self.entries.last().is_some_and(|r|r.fight==view.fight&&r.turn==view.turn){return;}
        """
        + text[b:]
    )
    for field in (
        "seen: usize,",
        "schedule: u64,",
        "seen: 0,",
        "schedule: path.rng ^ 0x6f1a85064,",
    ):
        if text.count(field) != 1:
            raise ValueError("different reservoir")
        text = text.replace(field, "")
    anchor = '"combat_panel":outcomes,'
    if text.count(anchor) != 1:
        raise ValueError("different emitter")
    text = text.replace(
        anchor,
        anchor
        + '"action_probability":panel.entries.iter().map(|r|softmax(&r.probabilities)).collect::<Vec<_>>(),',
    )
    path = TARGET.with_name("follow30.rs")
    path.write_text(text)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "follow30",
            "--locked",
            "--release",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def measures(turn, events):
    draws = stacks = 0
    for _, (t, _, _, e) in events:
        if t != turn:
            continue
        if e[0] == "draw" and not e[3]:
            draws += int(
                any(
                    k == "CorrosiveWave" and n > 0
                    for _, rows in e[4]
                    for k, _, n in rows
                )
            )
        if e[0] == "power" and e[1] == "Poison" and not e[3] and e[2] > 0:
            stacks += int(draws > 0)
    return draws, stacks


def check(key, seed, row=None):
    root = POLICIES[key]
    args = [
        BIN,
        root / "build.e2ew",
        root / "combat.e2ew",
        "Silent",
        str(seed),
        "cal",
        "-",
    ]
    env = dict(
        os.environ,
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(root / "edges.json"),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_COMBAT_PANEL="1",
        SPIRE_CHECK_EVENT="CorrosiveWave",
    )
    env.pop("SPIRE_BEFORE30", None)
    game = json.loads(subprocess.check_output(args, env=env, timeout=120))
    if row is not None and (
        game["picks"] != row["picks"]
        or game["floor"] != row["floor"]
        or review(game) != row["review"]
    ):
        raise ValueError("different trajectory")
    panel(game, "hard")
    windows = {
        f";{idx}-{t};"
        for idx, b in game["bosses"].items()
        for _, (t, _, _, e) in b["events"]
        if e[0] == "power" and e[1] == "CorrosiveWave" and e[3]
    }
    env["SPIRE_BEFORE30"] = "".join(sorted(windows))
    prior = json.loads(subprocess.check_output(args, env=env, timeout=120))
    if prior["bosses"] != game["bosses"] or prior["picks"] != game["picks"]:
        raise ValueError("observer changed battle")
    panel(prior, "hard")
    total = Counter(review(game))
    total["turns"] = len(windows)
    for group, prefix in [(game, "after"), (prior, "before")]:
        count, detail = inspect(group)
        total.update({prefix + "_" + k: v for k, v in count.items()})
        group["receipts"] = detail
    return dict(total), {"after": game["receipts"], "before": prior["receipts"]}


def inspect(game):
    totals = Counter()
    receipts = []
    for (index, j, t, start, choice, opts), probs in zip(
        game["combat_panel"], game["action_probability"], strict=True
    ):
        if len(opts) != len(probs) or abs(sum(probs) - 1) > 1e-5 or min(probs) < 0:
            raise ValueError("bad probabilities")
        battle = game["bosses"][str(j)]
        outcomes = []
        sequences = []
        scores = []
        for _, won, suffix, obs in opts:
            draws, stacks = measures(t, suffix)
            trial = {
                "boss": battle["boss"],
                "events": battle["events"][:start] + suffix,
                "observed": battle["observed"][:start] + obs,
            }
            base = fight(trial)
            adjusted = credit(trial, base)[0]
            scores.append(
                {
                    "original": scalar(base),
                    "adjusted": scalar(adjusted),
                    "axes": adjusted,
                    "local": 0.45 * won + 0.20 * scalar(adjusted),
                }
            )
            ticks, _ = trace(trial)
            damage = sum(
                n for i, _, n in ticks if i >= start and trial["events"][i][1][0] == t
            )
            outcomes.append([draws, stacks, damage, int(won)])
            sequences.append(
                [
                    ev[2]
                    for _, (moment, _, _, ev) in suffix
                    if moment == t and ev[0] == "play"
                ]
            )

        def link(x):
            return x[0] > 0 and x[1] > 0

        totals.update(
            states=1,
            actions=len(opts),
            actual=int(link(outcomes[choice])),
            missed=int(not link(outcomes[choice]) and any(map(link, outcomes))),
            possible=int(any(map(link, outcomes))),
            paid_possible=int(any(link(v) and v[2] > 0 for v in outcomes)),
            clear_possible=int(any(link(v) and v[3] for v in outcomes)),
        )
        receipts.append(
            {
                "fight": j,
                "index": index,
                "turn": t,
                "chosen": choice,
                "outcomes": outcomes,
                "probabilities": probs,
                "sequences": sequences,
                "scores": scores,
            }
        )
    return dict(totals), receipts


def run():
    result = {
        "binary": digest(BIN),
        "review": {s: check("pre", s) for s in (119303197, 119303359, 119901263)},
    }
    for key in ARMS:
        counts = Counter()
        lines = []
        for r in read(key)["Silent"]:
            if r["review"].get("wave_installs", 0):
                total, sample = check(key, r["opening"], r)
                counts.update(total)
                for window in ("before", "after"):
                    for item in sample[window]:
                        good = [
                            i
                            for i, x in enumerate(item["outcomes"])
                            if x[0] and x[1] and x[2] and x[3]
                        ]
                        if good and item["chosen"] not in good:
                            lines.append(
                                {"seed": r["opening"], "window": window, **item}
                            )
        result[key] = {
            "lock": lock(key),
            "counts": dict(counts),
            "missed_paid_clear": lines,
        }
        print(key, dict(counts))
    # Publish aggregates only. Keep the per-opening branches in the local run.
    Path("runs/g30/follow-detail.json").write_text(encode(result) + "\n")
    result["review"] = dict(
        sum((Counter(v[0]) for v in result["review"].values()), Counter())
    )
    for key in ARMS:
        examples = result[key].pop("missed_paid_clear")
        result[key]["missed_paid_clear_windows"] = len(examples)
        result[key]["affected_openings"] = len({x["seed"] for x in examples})
    Path("results/graph30-follow.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        run()
