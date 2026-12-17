"""Post-training diagnostic. Replay selected options without emitting learner rows."""

import argparse
import json
import subprocess
from pathlib import Path

from effect_rules import load_vocab
from v9_collect import ACTOR, ROLES, digest, read, weights
from v91_audit import card, write
from v91_collect import OUT, SOURCE


def normalize(game):
    # Omitted branches shift the absolute row offsets in a replay.
    skip = {"start", "end", "audit", "picks"}
    return {
        **{k: v for k, v in game.items() if k not in skip},
        "length": game["end"] - game["start"],
        "picks": [[*p[:-1], p[-1] - game["start"]] for p in game["picks"]],
    }


def summarize(game, ident, original):
    if normalize(game) != normalize(original):
        raise ValueError("replay diverged from stored branch")
    turns = set()
    removals = []
    plays = 0
    for event in game["audit"]:
        if event[0] == "remove":
            if event[2] == ident:
                removals.append(event[1])
        else:
            _, boss, turn, legal, chosen = event
            if chosen is not None and chosen not in legal:
                raise ValueError("invalid chosen action")
            if ident in legal:
                turns.add((boss, turn))
            plays += int(chosen == ident)
    if sum(e[0] == "remove" for e in game["audit"]) != game["removals"]:
        raise ValueError("shop action mismatch")
    return {"removed_at": removals, "playable_turns": len(turns), "manual_plays": plays}


def replay(actor, role, ids):
    v = load_vocab()
    groups = [
        "train",
        "confirm",
        *[f"probe-{i}" for i in range(int((OUT / "probe.complete").read_text()))],
    ]
    public, local = {}, {}
    for folder in groups:
        config = json.loads((OUT / folder / "config.json").read_text())
        if config[2:4] != list(map(digest, weights(SOURCE))):
            raise ValueError("changed source")
        for r, s, roots in config[-1]:
            if r != role:
                continue
            natural, *branches = read(OUT / folder / f"{r}-{s}.gz")
            for _, _, opts, _, i in natural["picks"]:
                if i not in roots:
                    continue
                for a, (kind, ident) in enumerate(opts):
                    if kind != 17 or card(v, ident) not in ids:
                        continue
                    name = card(v, ident)
                    key = f"{folder}-{r}-{s}-{i}-{a}"
                    path = OUT / (key + ".trace")
                    if not path.exists():
                        cmd = [
                            actor,
                            *weights(SOURCE),
                            r,
                            str(s),
                            config[0],
                            "-",
                            json.dumps(roots),
                            json.dumps([i, a]),
                        ]
                        result = subprocess.run(cmd, stdout=subprocess.PIPE, check=True)
                        path.write_bytes(result.stdout)
                    parent, *games = [
                        json.loads(x) for x in path.read_text().splitlines()
                    ]
                    if normalize(parent) != normalize(natural) or len(games) != 4:
                        raise ValueError("missing or mismatched replay")
                    ref = [
                        g for g in branches if g["fork"][0] == i and g["fork"][3] == a
                    ]
                    stats = [
                        summarize(g, ident, old)
                        for g, old in zip(games, ref, strict=True)
                    ]
                    local[key] = stats
                    public.setdefault(name, []).append(
                        {"source": folder.split("-")[0], "repeats": stats}
                    )
    if set(public) != set(ids):
        raise ValueError("requested card missing from fork grid")
    (OUT / f"details-{role}.json").write_text(json.dumps(local))
    write("playability-" + role.lower(), public)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--actor", type=Path, default=ACTOR)
    args = parser.parse_args()
    replay(args.actor, args.role, args.ids)
