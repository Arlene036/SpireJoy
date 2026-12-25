"""Post-selection audit. Legal play classes for each original instance in the last two bosses.

Uses only held-out games that were already completed. The log runs AFTER choosing the
action. No real-game inputs, interventions, or training filters.
"""

import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g15_collect import weights
from g21_collect import digest, read, write
from g24_sample import BUILD

SRC = BUILD / "examples/guide15.rs"
TRACE = BUILD / "examples/plays24.rs"
BIN = BUILD / "target/release/examples/plays24"

OBSERVER = """
if let Some(v) = &d.combat {
    if d.act == 3 && v.room == "boss" && d.dtype == dt::COMBAT_TURN {
        let state=path.env.rm().combat.as_ref().unwrap();
        let hand:Vec<_>=state.player.hand.iter().map(|x|x.get()).collect();
        let actions: Vec<_>=d.members.iter().enumerate().filter_map(|(cl,ids)|{
            if !matches!(row.cls_kind[cl],sts2_e2e::contracts::ak::PLAY | sts2_e2e::contracts::ak::PLAY_TARGET){return None;}
            let playable:Vec<_>=ids.iter().map(|&ix|hand[d.actions[ix]["card_index"].as_u64().unwrap() as usize]).collect();
            Some((cl,playable,z[cl]))
        }).collect();
        let log_index=path.history.fights[&v.fight]["events"].as_array().unwrap().len();
        eprintln!("{}",json!([v.fight,v.turn,log_index,hand,actions,c,z[c],state.player.energy,writer.count]));
    }
}
let c=if let Some(a)=std::env::var("SPIRE_AUDIT_ACTION").ok().filter(|v| !v.is_empty()) {
    let [index,pick]:[usize;2]=serde_json::from_str(&a).unwrap();
    if index==writer.count{
        assert!(d.dtype==dt::COMBAT_TURN && pick<z.len());
        pick
    } else {c}
} else {c};
"""


def build():
    text = SRC.read_text()
    token = "counts[usize::from(row.is_combat)] += 1;"
    if text.count(token) != 1:
        raise ValueError("missing decision")
    TRACE.write_text(text.replace(token, OBSERVER + token))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TRACE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--example",
            "plays24",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def replay(actor, path, h, s, override=None):
    a, c, d = weights(actor)
    res = subprocess.run(
        [BIN, a, c, h, str(s), "trace-eval", "-", "--draft", d],
        capture_output=True,
        check=True,
        env=dict(
            os.environ,
            SPIRE_AUDIT_ACTION=json.dumps(override) if override else "",
            SPIRE_RELATION=str(path / "relation.json"),
            VECLIB_MAXIMUM_THREADS="1",
        ),
    )
    (g,) = read(path / f"{h}-{s}.gz")
    if override:
        g = json.loads(res.stdout)
    elif json.loads(res.stdout) != g:
        raise ValueError("changed execution")
    trace = list(map(json.loads, res.stderr.splitlines()))
    for fight, t, index, hand, legal, _, z, _, _ in trace:
        b = g["bosses"][str(fight)]
        if not any(
            t == turn and index == i and sorted(hand) == zones[0]
            for i, turn, zones in b["zones"]
        ):
            raise ValueError("wrong decision snapshot")
        if any(val > z or not set(ids) <= set(hand) for _, ids, val in legal):
            raise ValueError("invalid legal actions")
    return g, trace


def windows(b, name):
    low, n = b["original"]
    ev = b["events"]
    for i, (_, (t, _, _, e)) in enumerate(ev):
        if (
            e[0] != "draw"
            or e[2].removesuffix("_CARD") != name
            or not low <= e[1] < low + n
        ):
            continue
        end = len(ev)
        for j in range(i + 1, len(ev)):
            _, (turn, _, _, event) = ev[j]
            if turn != t or (
                event[0] in ("draw", "play", "discard", "burn") and event[1] == e[1]
            ):
                end = j
                break
        yield i, end, t, e[1]


def summarize(g, trace, name):
    totals = Counter(games=1)
    rows = []
    for f, b in g["bosses"].items():
        for start, end, t, uid in windows(b, name):
            present = 0
            plays = []
            for fight, turn, i, hand, legal, c, z, energy, _ in trace:
                if not (
                    str(fight) == f and turn == t and start < i <= end and uid in hand
                ):
                    continue
                present += 1
                for cl, ids, value in legal:
                    if uid in ids:
                        plays.append([value - z, int(c == cl), energy, len(ids)])
            totals.update(
                draws=1,
                observed=int(present > 0),
                legal=int(bool(plays)),
                chosen=int(any(v[1] for v in plays)),
                merged=int(any(v[3] > 1 for v in plays)),
            )
            rows.append([int(f), t, present, max(plays, default=None)])
    return totals, rows


def main(edition):
    if edition == 23:
        import g23_run as env
    elif edition == 24:
        import g24_run as env
    else:
        raise ValueError("edition")
    from effect_rules import load_vocab

    names = load_vocab()
    watched = ("MASTER_PLANNER", "CORROSIVE_WAVE", "GRAND_FINALE", "THRASH", "JUGGLING")
    payload = {
        "model_version": edition,
        "source": digest(SRC),
        "observer": digest(TRACE),
        "groups": {},
    }
    reference = json.loads(Path(f"results/graph{edition}-usage.json").read_text())

    def audit(job):
        actor, folder, h, s, found = job
        game, trace = replay(actor, folder, h, s)
        return h, s, {name: summarize(game, trace, name) for name in sorted(found)}

    for arm in ["guide"] if edition == 23 else list(env.MAIN):
        folder = env.FOLDER / arm
        tasks = []
        counters = {n: Counter() for n in watched}
        for h in env.ROLES:
            for s in env.TEST:
                (g,) = read(folder / f"{h}-{s}.gz")
                if not g["won"]:
                    continue
                taken = {
                    names[o[c][1]][1].removesuffix("_CARD")
                    for _, _, o, c, _ in g["picks"]
                    if o[c][0] == 17
                }
                held = {name.removesuffix("_CARD") for name, _ in g["deck"]}
                found = taken & held & set(watched)
                if not found:
                    continue
                tasks.append((env.ACTORS[arm], folder, h, s, found))
        by_role = {h: {n: Counter() for n in watched} for h in env.ROLES}
        with ThreadPoolExecutor(int(os.getenv("SPIRE_OBSERVERS", "4"))) as pool:
            for h, s, summaries in pool.map(audit, tasks):
                for name, (total, rows) in summaries.items():
                    counters[name].update(total)
                    by_role[h][name].update(total)
                    if name == "MASTER_PLANNER":
                        print(arm, h, s, rows, flush=True)
        for h, records in by_role.items():
            for name, v in records.items():
                ref = reference[arm][h].get(name, {})
                if v["draws"] != ref.get("draw", 0) or v["games"] != ref.get(
                    "in_final", 0
                ):
                    raise ValueError(("inconsistent replay", arm, h, name, v, ref))
                if not 0 <= v["chosen"] <= v["legal"] <= v["observed"] <= v["draws"]:
                    raise ValueError("inconsistent window")
        payload["groups"][arm] = {"all": counters, **by_role}
        print(arm, counters, flush=True)
    write(Path(f"results/graph24-legal-{edition}.json"), payload)


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    main(int(sys.argv[1]))
