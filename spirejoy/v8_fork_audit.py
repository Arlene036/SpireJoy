"""After training, replay every unforced prefix to audit menu sampling bias."""

import argparse
import gzip
import json
import os
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from v5_report import CARDS
from v8_fork import ROLES, ROOT, SIM, path, schedule, verify, weights


def audit_start(item):
    role, s, split, _ = item
    with gzip.open(path("sample", role, s)) as f:
        original = [
            json.loads(line)
            for line in f
            if b'"root":' in line or b'"done":true' in line
        ]
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        dump = Path(td) / "rows"
        # With no children, only the independently sampled parent consumes policy RNG.
        output = subprocess.check_output(
            [SIM, *weights("parent"), role, str(s), "0", "0"],
            env=dict(os.environ, STS2_E2E_ROW_DUMP=str(dump)),
        )
        observed = list(map(json.loads, output.splitlines()))
        if original != observed:
            raise ValueError("Prefix replay diverged from the original sampled run")
        end = observed[-1]
        acts = [[] for _ in range(3)]
        with dump.open("rb") as f:
            for line in f:
                if b'"dtype":10,' not in line:
                    continue
                d = json.loads(line)
                ids = [d["toks"][t][2][17] for t in d["cls_tok"]]
                act = d["act"] - 1
                if len(acts[act]) == end["offsets"][act]:
                    match = next(m for m in observed[:-1] if m["act"] == act + 1)
                    if (
                        ids != match["offers"]
                        or d["floor"] != match["floor"]
                        or d["cls_kind"] != match["root"]["cls_kind"]
                    ):
                        raise ValueError("Offer audit does not match sampled state")
                acts[act].append(
                    [k for k, t in zip(ids, d["cls_kind"], strict=True) if t == 17]
                )
    if list(map(len, acts)) != end["visits"]:
        raise ValueError("Visit count mismatch")
    print("verified", role, split, end["visits"], flush=True)
    return role, split, acts, end["offsets"]


def expected_distinct(groups):
    # Choose one menu uniformly per act. An empty menu models an unreached index.
    never = {}
    for menus in groups:
        for k, count in Counter(k for menu in menus for k in set(menu)).items():
            never[k] = never.get(k, 1.0) * (1 - count / len(menus))
    return sum(1 - v for v in never.values())


def summary(items, role):
    v = load_vocab()
    all_acts = [
        (act, i)
        for r, _, acts, offsets in items
        if r == role
        for act, i in zip(acts, offsets, strict=True)
    ]
    all_menus = [m for a, _ in all_acts for m in a]
    early = [m for a, _ in all_acts for m in a[:5]]
    sampled = [a[i] for a, i in all_acts if i < len(a)]
    out = {}
    for label, group in (
        ("visited", all_menus),
        ("eligible", early),
        ("sampled", sampled),
    ):
        offered = Counter(v[k][1].removesuffix("_CARD") for m in group for k in set(m))
        out[label] = {
            "menus": len(group),
            "distinct": len(offered),
            "offers": {k: offered[k] for k in CARDS[role]},
        }
    out["expected_first_five"] = expected_distinct(
        [(a[:5] + [[]] * 5)[:5] for a, _ in all_acts]
    )
    out["expected_anywhere"] = expected_distinct([a for a, _ in all_acts if a])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    verify("sample")
    with ThreadPoolExecutor(args.jobs) as pool:
        items = list(pool.map(audit_start, schedule()))
    result = {r: summary(items, r) for r in ROLES}
    Path("results/v8-fork-coverage.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
