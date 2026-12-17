"""Audit public player self-reports and generate a review index, without policy data."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "preferences"
EXPERIENCE_FIELDS = "source location character ascension scope judgment axis subject alternative interpretation"
HEADERS = {
    "sources": "source platform channel provenance published seconds description_sha256 url",
    "experiences": EXPERIENCE_FIELDS,
    "exclusions": EXPERIENCE_FIELDS,
    "checks": "source second method floor turn observation",
}
SITES = {
    "bilibili": (r"BV[a-zA-Z0-9]{10}", "https://www.bilibili.com/video/{}/"),
    "youtube": (r"[\w-]{11}", "https://www.youtube.com/watch?v={}"),
}
JUDGMENTS = {"preferred", "positive", "negative", "mixed", "flat", "exclude"}


def read_table(root, name):
    with (root / f"{name}.csv").open(encoding="utf8", newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != HEADERS[name].split():
            raise ValueError(f"{name}: unexpected columns")
        for i, row in enumerate(rows, 2):
            if None in row or any(v is None or v != v.strip() for v in row.values()):
                raise ValueError(f"{name}:{i}: malformed fields")
            yield row


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(sources, experiences, checks):
    videos = {}
    for r in sources:
        key = r["source"]
        require(key not in videos and r["platform"] in SITES, f"{key}: source")
        pattern, url = SITES[r["platform"]]
        require(
            re.fullmatch(pattern, key, re.ASCII) and r["url"] == url.format(key),
            f"{key}: URL",
        )
        require(
            r["provenance"] in {"player_account", "review_only"},
            f"{key}: unsupported provenance",
        )
        date.fromisoformat(r["published"])
        require(
            r["channel"] and (not r["seconds"] or int(r["seconds"]) > 0),
            f"{key}: metadata",
        )
        digest = r["description_sha256"]
        if r["platform"] == "bilibili":
            require(
                re.fullmatch("[0-9a-f]{64}", digest) and r["seconds"],
                f"{key}: description",
            )
        else:
            require(not digest, f"{key}: unexpected digest")
        videos[key] = r

    points = set()
    for r in checks:
        key, method, sec = r["source"], r["method"], int(r["second"])
        point = (key, method, sec)
        require(
            key in videos and method in {"frame", "asr"} and point not in points,
            f"{key}: check",
        )
        require(
            0 <= sec < int(videos[key]["seconds"] or 0) and r["observation"],
            f"{key}: timestamp",
        )
        require(
            all(not r[k] or int(r[k]) > 0 for k in ("turn", "floor")), f"{key}: HUD"
        )
        if method == "asr":
            require(
                videos[key]["platform"] == "youtube"
                and not r["turn"]
                and not r["floor"],
                f"{key}: ASR",
            )
        points.add(point)

    used = set()
    identities = {}
    for r in experiences:
        key, loc, scope, j = r["source"], r["location"], r["scope"], r["judgment"]
        require(
            key in videos and (key, loc) not in used,
            f"{key}: duplicate or missing source",
        )
        used.add((key, loc))
        require(
            j == "exclude" or videos[key]["provenance"] == "player_account",
            f"{key}: no player account",
        )
        require(
            j in JUDGMENTS and scope in {"mechanism", "run", "context", "control"},
            f"{key}: taxonomy",
        )
        require((scope == "control") == (j == "exclude"), f"{key}: control")
        require(r["axis"] and r["subject"] and r["interpretation"], f"{key}: evidence")
        require(
            (j == "preferred") == bool(r["alternative"])
            and r["alternative"] != r["subject"],
            f"{key}: comparison",
        )
        hero, level = r["character"], r["ascension"]
        require(
            hero in {"Ironclad", "Silent", "unknown"}
            and (level == "?" or 0 <= int(level) <= 20),
            f"{key}: character or level",
        )
        require(
            j == "exclude"
            or (hero != "unknown" and (level == "?" or int(level) <= 10)),
            f"{key}: outside target game",
        )
        require(
            identities.setdefault(key, (hero, level)) == (hero, level),
            f"{key}: inconsistent context",
        )
        if m := re.fullmatch(r"frame:(\d+)", loc):
            require(
                j == "exclude" and (key, "frame", int(m[1])) in points,
                f"{key}: a frame is not a preference",
            )
        elif m := re.fullmatch(r"asr:(\d+)-(\d+)", loc):
            start, end = map(int, m.groups())
            require(
                0 <= start < end <= int(videos[key]["seconds"] or 0)
                and any(
                    k == key and kind == "asr" and start <= t <= end
                    for k, kind, t in points
                ),
                f"{key}: missing transcript check",
            )
        elif m := re.fullmatch(r"L(\d+)(?:-(\d+))?", loc):
            require(
                videos[key]["platform"] == "bilibili"
                and 0 < int(m[1]) <= int(m[2] or m[1]),
                f"{key}: line range",
            )
        else:
            require(
                videos[key]["platform"] == "youtube" and loc == "description",
                f"{key}: unsupported source of judgment",
            )
    require(
        identities and set(identities) == set(videos), "unreferenced or empty catalog"
    )
    return videos


def load(root=ROOT):
    sources = list(read_table(root, "sources"))
    reports = list(read_table(root, "experiences"))
    exclusions = list(read_table(root, "exclusions"))
    checks = list(read_table(root, "checks"))
    require(
        all(r["judgment"] != "exclude" for r in reports)
        and all(r["judgment"] == "exclude" for r in exclusions),
        "misfiled records",
    )
    experiences = reports + exclusions
    return validate(sources, experiences, checks), experiences, checks


def review_link(video, second=None):
    url = video["url"]
    if second is not None:
        url += ("?t=" if video["platform"] == "bilibili" else "&t=") + str(second)
    return url


def overview(videos, experiences, checks):
    reports = [r for r in experiences if r["judgment"] != "exclude"]
    comparisons = [r for r in reports if r["judgment"] == "preferred"]
    for key, rows in [
        ("catalog", list(videos.values())),
        ("reports", reports),
        ("comparisons", comparisons),
        ("checks", checks),
    ]:
        ids = {r["source"] for r in rows}
        channels = {videos[s]["channel"] for s in ids}
        print(f"{key}: {len(rows)} rows, {len(ids)} videos, {len(channels)} channels")
    print(
        "Reports per channel:", Counter(videos[r["source"]]["channel"] for r in reports)
    )
    for hero in ("Ironclad", "Silent"):
        these = [r for r in reports if r["character"] == hero]
        print(hero, len(these), Counter(r["judgment"] for r in these))
    for method in ("asr", "frame"):
        rows = [r for r in checks if r["method"] == method]
        print(method, len(rows), len({r["source"] for r in rows}))


def render(videos, experiences, checks):
    # Different links to the same video remain one source, including transcript windows.
    evidence = defaultdict(list)
    for r in checks:
        sec = int(r["second"])
        name = f"{r['method']} {sec // 60:02}:{sec % 60:02}"
        evidence[r["source"]].append(
            (sec, f"[{name}]({review_link(videos[r['source']], sec)})")
        )
    lines = [
        "# 玩家体验证据索引",
        "",
        "[采集与判定方法](README.md) · [逐时间点观察](checks.csv) · [玩家体验](experiences.csv) · [排除记录](exclusions.csv)",
        "",
        "链接指向来源，时间点用于复核局面或字幕。简介表达的感受未必对应抽查画面的那一秒。各行只供研究，不可作为战斗结果对训练。",
        "",
    ]
    for heading, judgments in [
        ("明确比较过的体验", {"preferred"}),
        ("单项体验", {"positive", "negative", "flat", "mixed"}),
        ("排除和反例", {"exclude"}),
    ]:
        rows = [r for r in experiences if r["judgment"] in judgments]
        lines.extend(
            [
                f"## {heading}（{len(rows)}）",
                "",
                "| 来源与定位 | 角色 | 类型 | 对象或相对次序 | 依据与局限 | 核查点 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for r in rows:
            key = r["source"]
            v = videos[key]
            loc = r["location"]
            at = int(loc.split(":")[1].split("-")[0]) if ":" in loc else None
            ref = f"[{v['channel']} · {loc}]({review_link(v, at)})"
            target = r["subject"] + (
                " ＞ " + r["alternative"] if r["alternative"] else ""
            )
            who = {"Ironclad": "战士", "Silent": "猎人", "unknown": "未确认"}[
                r["character"]
            ]
            if r["ascension"] != "?":
                who += " A" + r["ascension"]
            coords = [link for _, link in evidence[key]]
            if loc.startswith("asr:"):
                start, end = map(int, loc[4:].split("-"))
                coords = [link for sec, link in evidence[key] if start <= sec <= end]
            lines.append(
                "| "
                + " | ".join(
                    (
                        ref,
                        who,
                        r["judgment"],
                        target,
                        r["interpretation"],
                        " · ".join(coords) or "仅简介",
                    )
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines)


def verify_description(source, data, rows):
    """Recheck only identity, revision and locators. A digest cannot validate sentiment."""
    key = source["source"]
    require(
        data["bv"] == key
        and data["author"] == source["channel"]
        and data["duration"] == int(source["seconds"]),
        f"{key}: metadata changed",
    )
    desc = data["desc"].strip()
    require(
        hashlib.sha256(desc.encode()).hexdigest() == source["description_sha256"],
        f"{key}: description changed",
    )
    for r in rows:
        if r["source"] == key and r["location"].startswith("L"):
            first, *tail = map(int, r["location"][1:].split("-"))
            end = tail[0] if tail else first
            lines = desc.splitlines()
            require(
                end <= len(lines) and any(s.strip() for s in lines[first - 1 : end]),
                f"{key}: missing evidence lines",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-index", action="store_true")
    parser.add_argument(
        "--snapshots",
        type=Path,
        help="Verify Bilibili descriptions against local metadata snapshots",
    )
    args = parser.parse_args()
    videos, experiences, checks = load()
    overview(videos, experiences, checks)
    if args.write_index:
        (ROOT / "INDEX.md").write_text(
            render(videos, experiences, checks), encoding="utf8"
        )
    if args.snapshots:
        verified = 0
        for key, video in videos.items():
            if video["platform"] != "bilibili":
                continue
            data = json.loads((args.snapshots / (key + ".json")).read_bytes())
            verify_description(video, data, experiences)
            verified += 1
        print(f"{verified} local Bilibili snapshots verified")


if __name__ == "__main__":
    main()
