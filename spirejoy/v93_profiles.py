"""Estimate event co-occurrence from old simulation records, never from picks or rewards."""

from collections import Counter, defaultdict

from v9_collect import ROLES, ROOT, read, train_starts

AXES = ("draw", "discard", "gain", "burn")


def events(boss):
    active = []
    for _, (_, _, _, event) in boss["events"]:
        k = event[0]
        if k == "play":
            active.append((event[1], event[2], set()))
        elif k == "finish":
            if not active or event[1] != active[-1][0]:
                raise ValueError("mismatched play end")
            _, key, tags = active.pop()
            yield key.removesuffix("_CARD"), tags
        elif active and k in AXES:
            # Co-occurrence within a play can include relic triggers.
            uid, _, tags = active[-1]
            if k == "gain":
                if event[1] > 0:
                    tags.add(k)
            elif uid != event[1] and (k != "draw" or not event[3]):
                tags.add(k)
    if active:
        raise ValueError("partial play")


def profiles():
    # Each training parent gets one vote per observed identity and event axis.
    # A long suffix or a common replay cannot dominate the representation.
    counts = defaultdict(Counter)
    for n in range(4):
        folder = ROOT / "r0" / f"{n:02d}" / ("initial" if n == 0 else "V9-data")
        for role in ROLES:
            for s in train_starts(0, n):
                local = defaultdict(Counter)
                for g in read(folder / f"{role}-{s}.gz"):
                    for b in g["bosses"].values():
                        for name, tags in events(b):
                            local[name]["played"] += 1
                            local[name].update(tags)
                for name, record in local.items():
                    counts[name]["parents"] += 1
                    for k in AXES:
                        counts[name][k] += int(record[k] * 2 >= record["played"])
    return {
        name: [k for k in AXES if row["parents"] >= 2 and 2 * row[k] >= row["parents"]]
        for name, row in counts.items()
    }


if __name__ == "__main__":
    import json

    from v93_context import OUT

    data = profiles()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "profiles.json").write_text(json.dumps(data, sort_keys=True))
    print(len(data), Counter(k for t in data.values() for k in t))
