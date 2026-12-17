"""Complete the observed training vocabulary without a list of preferred cards."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from pulse_fit import STARTS
from pulse_reward import Pulse
from pulse_schedule import SELECTED
from v9_collect import ACTOR, PARENT, ROLES, collect, digest, read, weights
from v9_data import load_parent
from vector_pilot import inputs
from video_rules_audit import check_manifest

ROOT = Path("runs/fill")


def fill(menus, seen):
    """Greedy set cover with a load-balancing tie breaker independent of IDs."""
    missing = set().union(*menus.values()) - set(seen)
    counts = Counter()
    chosen = []
    order = {k: sha256(str(k).encode()).digest() for k in menus}
    while missing:
        key = min(
            menus, key=lambda k: (-len(menus[k] & missing), counts[k[0]], order[k])
        )
        if not menus[key] & missing:
            raise ValueError("no coverage progress")
        chosen.append(key)
        missing.difference_update(menus[key])
        counts[key[0]] += 1
    return chosen


def split(menus):
    """Pack multiple interventions per run into separate single-root sweeps."""
    groups = defaultdict(dict)
    used = Counter()
    for key, idx in menus:
        groups[used[key]][key] = idx
        used[key] += 1
    return list(groups.values())


def inventory(file):
    main, *branches = read(file)
    menus = {
        i: {v for kind, v in opts if kind == 17} for _, _, opts, _, i in main["picks"]
    }
    roots = {x["fork"][0] for x in branches}
    return menus, set().union(*(menus[i] for i in roots))


def plan():
    if check_manifest(SELECTED, "sweep", STARTS)[1:] != [
        digest(f) for f in weights(PARENT)
    ]:
        raise ValueError("changed parent")
    selected = []
    meta = {}
    for role in ROLES:
        menus = {}
        seen = set()
        for k, _, file in inputs():
            if k == role:
                seen.update(inventory(file)[1])
        for s in STARTS:
            key = f"{role}-{s}"
            x, prior = inventory(SELECTED / f"{key}.gz")
            menus.update({(key, i): v for i, v in x.items()})
            seen.update(prior)
        eligible = set().union(*menus.values())
        chosen = fill(menus, seen)
        after = seen.union(*(menus[k] for k in chosen))
        if eligible - after:
            raise ValueError("uncovered options")
        selected.extend(chosen)
        meta[role] = {
            "available": len(eligible),
            "before": len(eligible & seen),
            "planned": len(chosen),
            "parents": len({k for k, i in chosen}),
            "after": len(eligible & after),
        }
    return split(selected), meta


def gather(jobs, actor=ACTOR):
    schedule, meta = plan()
    print(meta, flush=True)
    for i, roots in enumerate(schedule):
        collect(
            ROOT / str(i),
            weights(PARENT),
            STARTS,
            "sweep",
            jobs,
            actor=actor,
            roots=roots,
            sparse=True,
        )


def verify():
    schedule, meta = plan()
    executables = set()
    hashes = []
    for i, roots in enumerate(schedule):
        src = ROOT / str(i)
        config = check_manifest(src, "sweep", STARTS)
        executables.add(config[0])
        if (
            config[1:] != [digest(w) for w in weights(PARENT)]
            or json.loads((src / "roots.json").read_bytes()) != roots
            or {f.stem for f in src.glob("*.gz")} != set(roots)
        ):
            raise ValueError("scheduler or checkpoint changed")
        hashes.append(digest(src / "roots.json"))
        for key, idx in roots.items():
            role, s = key.split("-")
            task = (role, int(s), src / f"{key}.gz")
            if read(task[-1])[0] != read(SELECTED / task[-1].name)[0]:
                raise ValueError("main run changed")
            *_, z = load_parent(task, None, taste=Pulse(role), sweep=True)
            if set(z) != {idx}:
                raise ValueError("wrong replay root")
            meta[role]["verified"] = meta[role].get("verified", 0) + 1
            meta[role]["options"] = meta[role].get("options", 0) + z[idx].shape[1]
    if len(executables) != 1:
        raise ValueError("mixed simulator versions")
    return {
        "roles": meta,
        "scheduler": hashes,
        "source": check_manifest(SELECTED, "sweep", STARTS),
        "simulator": executables.pop(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["plan", "gather", "verify"])
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.stage == "plan":
        print(plan()[1])
    elif args.stage == "gather":
        gather(args.jobs)
    else:
        print(json.dumps(verify(), indent=2))
