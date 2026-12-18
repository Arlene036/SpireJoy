"""Check if a stranded card type stays idle in a new continuation after the same action."""

from collections import Counter, defaultdict

import canopy_fit
import tandem_data
import wake_rewards
from braid_forks import ROOT
from braid_rewards import load
from effect_rules import load_vocab
from joyrm.braid import BraidRewardModel
from joyrm.realized import timeline
from junction_data import write
from relay_cache import paths
from v9_collect import read


def audit():
    model = BraidRewardModel()
    table = load()
    vocab = load_vocab()
    groups = [
        (m, "expanded" if m["key"] in table["expanded"] else "original")
        for m, _ in canopy_fit.groups(canopy_fit.data.load())
    ]
    groups.extend((m, "density") for m in tandem_data.load())
    menu = {}
    for m, split in groups:
        role, seed = m["key"].split("-")
        (x,) = read(paths("binary", role, int(seed))[0][0])
        p = next(p for p in x["picks"] if p[-1] == m["idx"])
        if [kind for kind, _ in p[2]] != [17, 17, 17, 18]:
            raise ValueError("different fork shape")
        offers = [vocab[k][1] if kind == 17 else None for kind, k in p[2]]
        menu[split, m["key"]] = (m["idx"], offers)
    if len(menu) != 160:
        raise ValueError("missing roots")
    blocked = defaultdict(set)
    counts = defaultdict(Counter)
    for split, key, i, _, g in wake_rewards.inputs():
        if split == "natural" or not g["won"]:
            continue
        r = model.evaluate(g)
        if r["reward"] != table[split][key][i]:
            raise ValueError("wrong judge")
        idx, opts = menu[split, key]
        j = i % 4
        for a in r["audit"]:
            if a["severity"] and r["gap_cost"] > 0:
                for h in ("overall", key.split("-")[0]):
                    counts[h].update(
                        flagged=1,
                        selected_type=int(opts[j] == a["key"]),
                        skip=int(j == 3),
                    )
                blocked[key, idx, j].add(a["key"])
    # Deduplicate a card type across training streams at the same root and action.
    # A held trajectory is a repeat of the intervention with new downstream actions.
    visits = Counter()
    for (key, idx), g in wake_rewards.held():
        j = visits[key, idx] % 4
        visits[key, idx] += 1
        for target in blocked.get((key, idx, j), ()):
            for h in ("overall", key.split("-")[0]):
                counter = counts[h]
                counter["opportunities"] += 1
                if not g["won"]:
                    continue
                counter["won"] += 1
                if not any(k == target for k, _ in g["deck"]):
                    continue
                counter["same_type"] += 1
                played = [
                    any(
                        p.key == target and not p.generated
                        for p in timeline(b)[1].values()
                    )
                    for b in g["bosses"].values()
                ]
                counter["played"] += int(any(played))
                counter["both"] += int(all(played))
                r = model.evaluate(g)
                counter["charged_again"] += int(
                    r["gap_cost"] > 0
                    and any(
                        a["key"] == target and a["severity"] > 0 for a in r["audit"]
                    )
                )
    if (
        len(visits) != 160
        or not all(n in (4, 12) for n in visits.values())
        or any(k[:2] not in visits for k in blocked)
    ):
        raise ValueError("unmatched held continuation")
    write(ROOT / "repeat.json", counts)
    print(counts)


if __name__ == "__main__":
    audit()
