"""Post-hoc checks for indirect credit and ties on a complete V9 branch grid."""

import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from effect_rules import load_vocab
from v9_collect import ROLES, ROOT, read
from v9_data import pairs
from v9_score import fights, score


def audit(folder):
    table = json.loads((ROOT / "calibration.json").read_text())
    vocab = load_vocab()
    out = {}
    for role in ROLES:
        count = Counter()
        for path in sorted(folder.glob(role + "-*.gz")):
            main, *branches = read(path)
            count["parents"] += 1
            grouped = defaultdict(list)
            for g in branches:
                grouped[g["fork"][0]].append(g)
            choices = {i: opts for _, _, opts, _, i in main["picks"]}
            for root, runs in grouped.items():
                opts = choices[root]
                count["menus"] += 1
                count["options"] += len(opts)
                grid = np.full((4, len(opts), 2), np.nan)
                plays = Counter()
                kept = Counter()
                for g in runs:
                    _, _, r, a, n = g["fork"]
                    if n != len(opts) or np.isfinite(grid[r, a]).any():
                        raise ValueError("invalid intervention")
                    w = int(g["won"])
                    stats = score(fights(g), table, role)
                    grid[r, a] = w, w * stats["S"]
                    count["won_branches"] += w
                    count["saturated"] += w * int(stats["S"] == 1)
                    count["zero_score_wins"] += w * int(stats["S"] == 0)
                    count["sustain_only_top"] += w * int(stats["top"] == ["sustain"])
                    if opts[a][0] == 17:
                        name = vocab[opts[a][1]][1].removesuffix("_CARD")
                        kept[a] += int(
                            any(k.removesuffix("_CARD") == name for k, _ in g["deck"])
                        )
                        plays[a] += int(
                            any(
                                e[0] == "play" and e[2].removesuffix("_CARD") == name
                                for b in g["bosses"].values()
                                for _, (_, _, _, e) in b["events"]
                            )
                        )
                for i, j in combinations(range(len(opts)), 2):
                    count["possible_pairs"] += 1
                    if grid[:, [i, j], 0].all():
                        count["all_eight_wins"] += 1
                        count["four_ties"] += int(
                            np.array_equal(grid[:, i, 1], grid[:, j, 1])
                        )
                        count["all_perfect"] += int((grid[:, [i, j], 1] == 1).all())
                        count["all_zero"] += int((grid[:, [i, j], 1] == 0).all())
                for alpha, tag in [(0.0, "W"), (0.8, "R")]:
                    preferred = pairs(grid, alpha)
                    count[tag + "_menus"] += int(bool(preferred))
                    count[tag + "_pairs"] += len(preferred)
                    for i, j in preferred:
                        count[tag + "_both_always_win"] += int(grid[:, [i, j], 0].all())
                        count[tag + "_skip_beats_card"] += int(
                            opts[i][0] == 18 and opts[j][0] == 17
                        )
                        count[tag + "_card_beats_skip"] += int(
                            opts[i][0] == 17 and opts[j][0] == 18
                        )
                        if opts[i][0] == 17:
                            count[tag + "_winning_card_pairs"] += 1
                            count[tag + "_card_absent_all_four"] += int(not kept[i])
                            count[tag + "_no_matching_boss_plays"] += int(not plays[i])
                            count[tag + "_matching_boss_plays_all_four"] += int(
                                plays[i] == 4
                            )
        out[role] = dict(count)
    return out


if __name__ == "__main__":
    result = audit(ROOT / "r0" / "00" / "initial")
    print(json.dumps(result, indent=2))
