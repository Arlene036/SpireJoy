"""Read-only coverage diagnostics. Outcomes belong to runs, not individual choices."""

import json
from collections import Counter
from pathlib import Path

from axis_rollout import OPENINGS, actors
from effect_rules import load_vocab
from prism_forks import MAX_PROB
from pulse_reward import Pulse
from relay_cache import ROOT, paths
from relay_explore import BINARY, EPS, mixed
from relay_explore import ROOT as MIX
from stride_coverage import names
from v5_report import CARDS
from v9_collect import ROLES, digest, read
from v9_data import decode


def use(card, bosses):
    """Observed titles only. Cannot attribute a duplicate's play to a specific pick."""
    draws = []
    plays = []
    for boss in bosses:
        events = [
            e
            for _, (*_, e) in boss["events"]
            if e[0] in ("draw", "play") and e[2].removesuffix("_CARD") == card
        ]
        draws.append(sum(e[0] == "draw" for e in events))
        plays.append(sum(e[0] == "play" for e in events))
    return {
        "winning_runs": 1,
        "drawn": int(any(draws)),
        "used": int(any(plays)),
        "used_twice_or_more": int(sum(plays) >= 2),
        "both_bosses": int(all(plays)),
        "drawn_unused": int(any(draws) and not any(plays)),
        "draw_events": sum(draws),
        "play_events": sum(plays),
    }


def data(mixture, role):
    stats = Counter()
    details = {k: Counter() for k in CARDS[role]}
    picks = {k: Counter() for k in CARDS[role]}
    rule = Pulse(role)
    vocab = load_vocab()
    for s in OPENINGS:
        src = MIX / f"{role}-{s}.gz" if mixture else paths("binary", role, s)[0][0]
        (g,) = read(src)
        if mixture:
            z = dict(g["base_draft"])
        else:
            z = {
                r["index"]: r["logits"]
                for r in decode(src.with_suffix(".bin"))
                if r["dtype"] == 10 and not r["is_combat"]
            }
        won = int(g["won"])
        high = int(rule.target(g) >= rule.reference["cut"])
        accepted = set()
        seen = False
        for _, _, opts, a, i in g["picks"]:
            p, q = mixed(z.pop(i))
            if len(opts) != len(p):
                raise ValueError("different screen")
            if len(opts) < 2:
                continue
            rare = p < MAX_PROB
            chosen = int(rare[a])
            stats.update(
                menus=1,
                options=len(opts),
                rare=int(rare.sum()),
                rare_selected=chosen,
                expected=float((q if mixture else p)[rare].sum()),
                deviations=int(a != p.argmax()),
            )
            seen |= bool(chosen)
            cards = names(vocab, opts)
            if a in cards:
                accepted.add(cards[a])
            for k in set(cards.values()).intersection(picks):
                m = cards.get(a) == k
                picks[k].update(
                    offered=1, sampled=int(m), samples_in_wins=int(m and won)
                )
        if any(len(a) > 1 for a in z.values()):
            raise ValueError("unaccounted menus")
        if won:
            if len(g["bosses"]) != 2:
                raise ValueError("incomplete boss log")
            for k in accepted.intersection(details):
                details[k].update(use(k, g["bosses"].values()))
        stats.update(
            games=1,
            wins=won,
            high=high,
            rare_runs=int(seen),
            rare_wins=int(seen and won),
            rare_high=int(seen and high),
        )
    return {"all": stats, "observed": picks, "late_use": details}


def compare():
    study = json.loads((MIX / "audit.json").read_text())
    prior = json.loads((ROOT / "coverage-binary.json").read_text())
    if (
        study["epsilon"] != EPS
        or study["actors"] != list(map(digest, actors("binary")))
        or study["program"] != digest(BINARY)
    ):
        raise ValueError("different collection")
    study["base"] = prior
    for role in ROLES:
        for flag, key, expected in (
            (False, "base", prior[role]["all"]),
            (True, "mixed", study["roles"][role]),
        ):
            row = data(flag, role)
            if any(row["all"][k] != v for k, v in expected.items()):
                raise ValueError("different choice counts")
            if flag:
                study.setdefault(key, {})[role] = row
            else:
                for k, values in row["observed"].items():
                    if any(
                        prior[role]["observed"][k][field] != n
                        for field, n in values.items()
                    ):
                        raise ValueError("different card counts")
                prior[role]["all"] = row["all"]
                prior[role]["late_use"] = row["late_use"]
            print(role, key, row["all"])
    del study["roles"]
    study["reference_cut_probability"] = MAX_PROB
    study["other_start"] = json.loads((ROOT / "coverage-span.json").read_text())
    Path("results/relay-exposure.json").write_text(
        json.dumps(study, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    compare()
