"""Local side-by-side replay for natural starts and the complete training menu set."""

import json
from collections import defaultdict
from pathlib import Path

from switch_review import comparison, display_menu, write_review
from tempo_data import paths
from tempo_reward import Tempo, normalize, observe
from tempo_steps import LABEL, files_for
from tempo_trial import FRESH_EVAL, POLICIES, ROOT
from v9_collect import ROLES, read
from v9_data import decode


def all_menus(report, rules, *, sources=None, arm="tempo", extra=None):
    from v8_model import N

    data = {k: [] for k in ROLES}
    count = 0
    names = ["纯胜负", "Pulse 回报", "Tempo 回报", "固定高分胜率"]
    if extra:
        names.insert(3, extra[0])
    for _, role, seed, path in paths() if sources is None else sources:
        g, *rest = read(path)
        groups = defaultdict(list)
        for x in rest:
            groups[x["fork"][0]].append(x)
        states = {
            r["index"]: r
            for r in decode(path.with_suffix(".bin"))
            if r["index"] in groups
        }
        for act, floor, opts, _, i in g["picks"]:
            if i not in groups:
                continue
            deck, relics, offers = display_menu(states[i], N.C)
            if len(opts) != len(offers):
                raise ValueError("different menu")
            count += len(opts)
            by_option = [[] for _ in opts]
            for h in groups.pop(i):
                s = rules[role].base.target(h)
                e = normalize(observe(h)[0], rules[role].q)
                w = int(h["won"])
                high = int(w and s >= rules[role].base.reference["cut"])
                scores = [w, 0.2 * w + 0.8 * s, 0.2 * w + 0.8 * max(e, s), high]
                if extra:
                    scores.insert(3, 0.2 * w + 0.8 * extra[1][role].target(h))
                by_option[h["fork"][3]].append(scores)
            if len(set(map(len, by_option))) != 1 or not by_option[0]:
                raise ValueError("missing continuation")
            streams = [
                [
                    [
                        sum(x[0] for x in opt),
                        len(opt),
                        round(sum(x[j] for x in opt) / len(opt), 4),
                    ]
                    for opt in by_option
                ]
                for j in range(len(names))
            ]
            data[role].append(
                {
                    "seed": seed,
                    "act": act,
                    "floor": floor,
                    "offers": offers,
                    "relics": relics,
                    "cards": list(deck.items()),
                    "size": deck.total(),
                    "streams": streams,
                    "names": names,
                }
            )
        if groups:
            raise ValueError("missing training menu")
    expected = report["training"][arm]["training"]
    if (
        count != expected["options"]
        or sum(map(len, data.values())) != expected["menus"]
    ):
        raise ValueError("coverage mismatch")
    return {
        k: sorted(v, key=lambda r: (r["seed"], r["floor"])) for k, v in data.items()
    }


def generate():
    rules = {k: Tempo(k) for k in ROLES}
    report = json.loads(Path("results/tempo.json").read_text())
    data = comparison(
        ROOT,
        (*POLICIES, LABEL),
        FRESH_EVAL,
        files_for,
        report,
        engine=lambda g, role: normalize(observe(g)[0], rules[role].q),
    )
    data["menus"] = all_menus(report, rules)
    write_review(data, ROOT, "tempo")


if __name__ == "__main__":
    generate()
