"""One late reward fork per eligible start. Kept outside all training directories."""

import argparse
import json
from collections import Counter

import torch

from metrics import measure
from v2_env import ROLES, load, run, store
from v2_signal import V, clean, opt
from v2_train import digest
from v4_data import TEST
from v4_train import AGENT, actor, fingerprint
from v5_eval import ROOT, check
from v5_train import restore


def eligible(p):
    return (
        p["type"] == 10
        and p["act"] == 3
        and p["floor"] >= 39
        and 17 in p["kinds"]
        and p["kinds"].count(18) == 1
        and set(p["kinds"]) == {17, 18}
    )


def analyze(d, j):
    arms = [d, *d["siblings"]]
    p = d["path"][j]
    actions = [arm["path"][j]["selected"] for arm in arms]
    if sorted(actions) != list(range(len(p["kinds"]))):
        raise ValueError("Missing fork arm")
    skip = p["kinds"].index(18)
    passed = arms[actions.index(skip)]
    win = passed["outcome"] == "won"
    take = p["selected"] != skip
    out = Counter(
        menus=1,
        arms=len(arms),
        policy_won=int(d["outcome"] == "won"),
        skip_won=int(win),
    )
    out["all_won"] += int(all(e["outcome"] == "won" for e in arms))
    out["all_lost"] += int(all(e["outcome"] == "lost" for e in arms))
    out["multiple_wins"] += int(sum(e["outcome"] == "won" for e in arms) > 1)
    out["took" if take else "skipped"] += 1
    out["all_won_and_took"] += int(take and out["all_won"])
    if take:
        got = d["outcome"] == "won"
        out[
            "take_" + ("win" if got else "loss") + "_skip_" + ("win" if win else "loss")
        ] += 1
        k = clean(V[opt(p, p["selected"])][1])
        tail = d["trace"][p["seen"] :]
        played = any(r[6] == "play" and r[4] and clean(r[4]) == k for r in tail)
        out["taken_name_manually_played"] += int(played)
        if all(clean(key) != k for key, _ in p["deck"]):
            out["new_name"] += 1
            out["new_name_played"] += int(played)
            out["new_name_played_both_win"] += int(played and win and got)

        if win and got:

            def highlight(e):
                return measure(dict(e, char=e["role"], trace=e["trace"][p["seen"] :]))[
                    "fun"
                ]

            a, b = highlight(d), highlight(passed)
            out["both_win_take_only_highlight"] += int(a and not b)
            out["both_win_skip_only_highlight"] += int(b and not a)
    else:
        out["skipped_lost_winning_alternative"] += int(
            not win and any(e["outcome"] == "won" for e in arms)
        )
    return out


def main(n, jobs, version="V5"):
    root = ROOT
    if version == "V6-R":
        from v6_eval import ROOT as current
        from v6_scale import balanced

        root = current
    torch.set_num_threads(1)
    model = restore() if version == "V5" else balanced()
    stamp = fingerprint(model)
    sim = digest(AGENT)
    choose = actor(model)

    def one(c, s):
        path = root / "late" / stamp / f"{c}-{s}.gz"
        src = load(root / "paired" / stamp / path.name)
        check(src, c, s)
        if (src["agent"], src["policy"]) != (sim, stamp):
            raise ValueError("Unknown policy")
        j = next((i for i, p in enumerate(src["path"]) if eligible(p)), None)
        if j is None:
            return c, Counter(ineligible=1)
        if not path.exists():
            d = run(c, s, choose, fork=lambda p, past: eligible(p), observe=True)
            store(path, dict(d, policy=stamp, agent=sim))
        d = load(path)
        check(d, c, s)
        if (d["agent"], d["policy"]) != (sim, stamp) or not d["path"][j].get("saved"):
            raise ValueError("Invalid replay")
        if (
            d["trace"] != src["trace"]
            or d["events"] != src["events"]
            or d["outcome"] != src["outcome"]
            or d["deck"] != src["deck"]
            or [p["selected"] for p in d["path"]]
            != [p["selected"] for p in src["path"]]
        ):
            raise ValueError("Policy replay diverged")
        p = src["path"][j]
        for e in d["siblings"]:
            check(e, c, s)
            if (
                e["path"][j]["tokens"] != p["tokens"]
                or e["path"][j]["actions"] != p["actions"]
                or e["trace"][: p["seen"]] != d["trace"][: p["seen"]]
            ):
                raise ValueError("Inconsistent fork")
        return c, analyze(d, j)

    results = {c: Counter() for c in ROLES}
    # Only the collector thread updates the accumulators.
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(jobs) as pool:
        work = [pool.submit(one, c, s) for s in TEST[:n] for c in ROLES]
        for i, t in enumerate(as_completed(work), 1):
            c, stats = t.result()
            results[c].update(stats)
            print(i, len(work), c, stats.get("arms", 0), flush=True)
    out = {"policy": stamp, "agent": sim, "per_role": n, **results}
    (root / f"late-{n}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(results, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=96)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--version", choices=("V5", "V6-R"), default="V5")
    args = cli.parse_args()
    if not (0 < args.count <= len(TEST)):
        cli.error("Invalid sample size")
    main(args.count, args.jobs, args.version)
