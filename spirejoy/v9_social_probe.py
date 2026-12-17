"""Offline audience-cue and simulator coverage audits. No training or text export."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

CUE = re.compile("爽|舒服|丝滑|解压|过瘾")
REPORT = Path("results/v9-social.csv")
WIDTHS = (15, 10, 30)


def read_rows(folder, source):
    """Read a local per-video cache or the public comment.bilibili.com/<cid>.xml format."""
    bv, cid = source["bv"], source["cid"]
    if not re.fullmatch(r"BV\w{10}", bv) or not cid.isdecimal():
        raise ValueError("Invalid source identifier")
    path = folder / (bv + ".json")
    if path.exists():
        data = json.loads(path.read_bytes())
        if (data["bv"], str(data["cid"]), int(data["seconds"])) != (
            bv,
            cid,
            int(source["seconds"]),
        ):
            raise ValueError("Video or duration mismatch")
        return data["rows"]
    root = ElementTree.parse(folder / (cid + ".xml"))
    if root.findtext("chatid") != cid:
        raise ValueError("Comment stream mismatch")
    rows = []
    for d in root.iter("d"):
        fields = d.get("p", "").split(",")
        if len(fields) >= 7 and fields[6] and d.text:
            rows.append((float(fields[0]), fields[6], d.text.strip()))
    return rows


def summarize(rows, duration, width):
    """Count literal mentions, including hypothetical and negative uses."""
    if duration <= 0 or width <= 0:
        raise ValueError("Nonpositive duration or width")
    people, cues = defaultdict(set), defaultdict(set)
    dropped = 0
    for t, sender, msg in rows:
        if not (0 <= t < duration) or sender is None or sender == "":
            dropped += 1
            continue
        start = math.floor(t / width) * width
        people[start].add(sender)
        if CUE.search(msg):
            cues[start].add(sender)

    stats = {
        "width": width,
        "comments": len(rows),
        "excluded": dropped,
        "intervals": math.ceil(duration / width),
        "active": len(people),
        "cue_intervals": len(cues),
        "two_plus": sum(len(ids) >= 2 for ids in cues.values()),
    }
    for prefix, after in (("peak", 0), ("after60", 60)):
        eligible = [t for t in people if t >= after]
        top = min(eligible, key=lambda t: (-len(people[t]), t), default=None)
        stats[prefix + "_start"] = top
        stats[prefix + "_senders"] = len(people.get(top, ()))
        stats[prefix + "_mentions"] = len(cues.get(top, ()))
    return stats


def recalculate(folder, manifest):
    seen = set()
    for m in manifest:
        if m["bv"] in seen:
            raise ValueError("Duplicate source")
        seen.add(m["bv"])
        source = {key: m[key] for key in ("author", "bv", "cid", "seconds")}
        rows = read_rows(folder, source)
        for width in WIDTHS:
            yield source | summarize(rows, int(source["seconds"]), width)


def totals(records):
    for width in WIDTHS:
        table = [r for r in records if int(r["width"]) == width]
        for group in [*sorted({r["author"] for r in table}), "all"]:
            sample = [r for r in table if group == "all" or group == r["author"]]
            counts = {
                k: sum(int(r[k]) for r in sample)
                for k in (
                    "comments",
                    "excluded",
                    "intervals",
                    "active",
                    "cue_intervals",
                    "two_plus",
                )
            }
            for prefix in ("peak", "after60"):
                for n in (1, 2):
                    counts[f"{prefix}_ge{n}"] = sum(
                        int(r[prefix + "_mentions"]) >= n for r in sample
                    )
            print(width, group, len(sample), counts)


def fork_counts(menus):
    """All-win ties are opportunities for shadow comparisons, never preference labels."""
    counts = {
        "menus": 0,
        "branches": 0,
        "tied_menus": 0,
        "tied_pairs": 0,
        "strict_pairs": 0,
    }
    for m in menus:
        y = m["outcomes"]
        won = [i for i in range(y.shape[1]) if y[:, i].all()]
        lost = [i for i in range(y.shape[1]) if not y[:, i].any()]
        counts["menus"] += 1
        counts["branches"] += y.size
        counts["tied_menus"] += int(len(won) >= 2)
        counts["tied_pairs"] += math.comb(len(won), 2)
        counts["strict_pairs"] += len(won) * len(lost)
    return counts


def forks():
    from v8_fork_data import runs
    from v8_late import panels

    extra = panels()
    for split in ("train", "validation"):
        menus = list(runs(split)) + extra[split]
        for role in ("Ironclad", "Silent"):
            print(split, role, fork_counts(m for m in menus if m["role"] == role))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, default=REPORT)
    parser.add_argument(
        "--recount", type=Path, help="directory of local XML files or caches"
    )
    parser.add_argument("--out", type=Path, help="write recomputed aggregate counts")
    parser.add_argument(
        "--forks", action="store_true", help="requires local V8 replay grids"
    )
    args = parser.parse_args()
    with args.table.open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    if args.recount:
        data = list(
            recalculate(args.recount, (r for r in data if r.get("width", "15") == "15"))
        )
        if args.out:
            with args.out.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
    elif args.out:
        parser.error("--out requires --recount")
    totals(data)
    if args.forks:
        forks()
