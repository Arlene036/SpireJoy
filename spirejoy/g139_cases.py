"""Post-hoc mark returns and timing. This module never runs during training."""

import json
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import g139_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g104_context import GRAPH
from g129_startup import CARD, observe
from g139_natural import nested
from v8_collect import digest
from v9_data import decode


def inspect(b):
    obs = observe(b)
    if not obs["installed"]:
        return None
    entries = b["events"]
    marked = set()
    draws = []
    manual = []
    discarded = []
    other = []
    when = next(i for i, (_, _, _, e) in entries if e[0] == "play" and e[2] == CARD)
    for i, (t, _, _, e) in entries:
        if i <= when:
            continue
        flags = set(b["observed"][i][1])
        if e[:3] == ["flash", "MasterPlanner", "self"] and i + 1 < len(entries):
            gain = set(b["observed"][i + 1][1]) - flags
            prev = entries[i - 1][1][3]
            if len(gain) == 1 and prev[0] == "finish" and prev[1] in gain:
                marked.update(gain)
        if e[0] in ("play", "draw", "discard"):
            if e[1] in flags & marked:
                if e[0] == "draw":
                    draws.append(t)
                elif e[0] == "play" and not e[3]:
                    manual.append(t)
                elif e[0] == "discard":
                    discarded.append(t)
            elif e[0] == "discard":
                other.append(t)
    return {
        "room": b["room"],
        "act": b["act"],
        "turn": entries[when][1][0],
        "marks_matched": len(marked),
        "returns": draws,
        "manual": manual,
        "discarded": discarded,
        "others": other,
        "including_unlinked": obs,
    }


def analyze(r, words, focus):
    s = r["opening"]
    p = play.path("joint", "Silent", s)
    if digest(p) != r["event_hash"]:
        raise ValueError("incorrect game")
    result = {}
    later = []
    for pick, state, plain in zip(
        r["picks"], r["context57"], r["plain138"], strict=True
    ):
        act, floor, opts, chosen, _i = pick
        options = [
            words[j] if k == 17 else "skip" if k == 18 else f"other_{k}"
            for k, j in opts
        ]
        if result:
            later.append(
                {
                    "floor": floor,
                    "taken": options[chosen],
                    "available": sorted(focus.intersection(options)),
                }
            )
        elif options[chosen] == CARD:
            probs = nested(state, pick, plain)[3]
            result = {
                "opening": s,
                "at": floor,
                "act": act,
                "options": options,
                "n": len(state[1]),
                "support": [k for k in state[1] if k in focus],
                "snapshot": state[1],
                "prob": {k: float(v[chosen]) for k, v in probs.items()},
            }
    if not result:
        raise ValueError("missing choice")
    battles = json.loads(zlib.decompress(p.read_bytes()))["bosses"]
    events = [x for i in range(len(battles)) if (x := inspect(battles[str(i)]))]
    return result | {"later": later, "stop": r["floor"], "uses": events}


def verify_overlap(s, words):
    """Replay each legal target to check the exact instance discarded."""
    h = "Silent"
    cmd, env = play.settings("joint", h, s, False)
    env["SPIRE_TRAIL54"] = "1"
    src = json.loads(zlib.decompress(play.path("joint", h, s).read_bytes()))
    with TemporaryDirectory() as tmp:
        dst = Path(tmp) / "cal"
        args = cmd.copy()
        args[5:7] = ["trace-cal", dst]
        root = json.loads(execute(args, env).stdout)
        if root["bosses"] != src["bosses"] or root["picks"] != src["picks"]:
            raise ValueError("failed to reproduce case")
        (battle,) = [k for k, v in root["bosses"].items() if inspect(v) is not None]
        b = root["bosses"][battle]
        turns = {i: t for i, k, t, *_ in root["probes51"] if k == int(battle)}
        rows = [r for r in decode(dst) if r["index"] in turns and r["dtype"] == 2]
    discards = [i for i, (_, _, _, e) in b["events"] if e[0] == "discard"]
    observed = []
    for row, i in zip(rows, discards, strict=True):
        j = row["index"]
        if b["events"][i][1][0] != turns[j] or not (row["cls_kind"] == 6).all():
            raise ValueError("cannot match menu")
        options = []
        for a, idx in enumerate(row["cls_tok"]):
            cut = root["trace54"][:j] + [[2, a, len(row["cls_tok"])]]
            g = json.loads(execute(cmd, dict(env, SPIRE_PREFIX62=encode(cut))).stdout)
            v = g["bosses"][battle]
            e = v["events"][i][1][3]
            flag = bool(row["cont"][idx, 9])
            ident = words[int(row["cat"][idx, 17])]
            if (
                g["trace54"][: j + 1] != cut
                or v["events"][:i] != b["events"][:i]
                or e[0] != "discard"
                or e[2] != ident
                or flag != (e[1] in b["observed"][i][1])
                or v["observed"][i][1] != b["observed"][i][1]
            ):
                raise ValueError("different candidate")
            options.append([ident, e[1], flag])
        observed.append(
            {"turn": turns[j], "index": j, "options": options, "taken": int(row["a"])}
        )
    return observed


def main():
    nodes = json.loads(GRAPH.read_text())["nodes"]
    focus = set(next(v for v in nodes if v["id"] == CARD)["groups"][0]["targets"])
    words = {i: name(t) for i, (kind, t) in vocab().items() if kind == "card"}
    rows = [
        analyze(r, words, focus)
        for r in play.read("joint")["Silent"]
        if CARD in r["usage"]
    ]
    for r in rows:
        if any(x["returns"] for x in r["uses"]):
            r["verified_targets"] = verify_overlap(r["opening"], words)
    out = {
        "support_set": sorted(focus),
        "runs": rows,
        "source": {
            str(p): digest(Path(p))
            for p in (
                GRAPH,
                "g139_cases.py",
                "v9_data.py",
                play.BIN,
                "g139_natural.py",
                "g129_startup.py",
                play.file("joint"),
            )
        },
    }
    Path("results/graph139-cases.json").write_text(encode(out) + "\n")
    for r in rows:
        print(
            r["opening"],
            r["n"],
            len(r["support"]),
            [
                (t["marks_matched"], len(t["returns"]), len(t["discarded"]))
                for t in r["uses"]
            ],
        )


if __name__ == "__main__":
    main()
