"""Replay-only observer. Bind visible status changes to a physical play interval.

Never attribute an unseen source to the player. This observer checks temporal
coincidence, target, instance and amount. It is not an intervention.
"""

import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from horizon_collect import WORK
from pulse_reward import Pulse
from pulse_trace import without_extra
from relay_cache import ROOT
from span_latency import aggregate, summary
from span_trace import count, recurrent, tail
from v9_collect import ROLES, digest, read

PIN = "94109abe06eaac29ea119966c94e9aae8b630c614a8e88b6333029b1fb5916b4"
BINARY = WORK / "target/release/examples/relay_trace"


def snapshots(text):
    token = "let info = match e {"
    if text.count(token) != 1:
        raise ValueError("expected one trace extension")
    text = text.replace(
        token,
        token
        + """
                    E::CardPlayStarted { .. } | E::CardPlayFinished { .. } => {
                        let snapshot:Vec<_> = s.creatures.iter().map(|c| {
                            let id = c.id.get();
                            json!([id, status_at(s,id)])
                        }).collect();
                        Some(json!(snapshot))
                    }
    """,
    )
    return text


def build():
    src = Path("examples/v9.rs")
    if digest(src) != PIN:
        raise ValueError("need the reviewed event schema")
    text = snapshots(src.read_text())
    path = WORK / "examples/relay_trace.rs"
    path.write_text(text)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--example",
            "relay_trace",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def flatten(view):
    return {(target, kind, uid): n for target, rows in view for kind, uid, n in rows}


def bind(boss):
    """Require one unnested play with matching receipt and exact net increase."""
    active = []
    proven = {}
    last = {}
    samples = []
    for i, (turn, _, _, e) in boss["events"]:
        tag = e[0]
        if tag == "play":
            if active:
                active[-1]["nested"] = True
            active.append(
                {
                    "uid": e[1],
                    "start": flatten(e[-1]),
                    "gain": Counter(),
                    "nested": False,
                    "turn": turn,
                }
            )
        elif tag == "power" and active and e[2] > 0 and not e[3]:
            target, by = e[4]
            if by in (None, "self"):
                active[-1]["gain"][target, e[1]] += e[2]
        elif tag == "finish":
            row = active.pop()
            if row["uid"] != e[1]:
                raise ValueError("unbalanced plays")
            last[turn] = i
            if row["nested"] or row["turn"] != turn or not turn:
                continue
            after = flatten(e[-1])
            prior = row["start"]
            for key, n in after.items():
                delta = n - prior.get(key, 0)
                if (
                    delta > 0
                    and delta == row["gain"][key[:2]]
                    and sum(k[:2] == key[:2] for k in after) == 1
                ):
                    proven[key] = i
        elif tag == "hit" and not active:
            dealer, amount, states = e[5]
            loss = max(0, e[2] - max(e[3], 0))
            if turn and dealer is None and loss > 0:
                choices = [
                    (e[1], name, uid, n, (e[1], name, uid) in proven)
                    for name, uid, n in states
                    if n >= 2
                ]
                samples.append((i, (turn, loss, amount, choices)))
    if active:
        raise ValueError("incomplete plays")
    return [r for i, r in samples if r[0] in last and i > last[r[0]]]


def examine(trace, game):
    results = Counter()
    for b in trace["bosses"].values():
        packets = bind(b)
        for _, (*_, e) in b["events"]:
            if e[0] in ("play", "finish"):
                e.pop()
        older = count(b)
        if len(packets) != len(tail(b)):
            raise ValueError("different event windows")
        size = len(packets)
        bound = recurrent(packets)
        if bound > older["recurrent"]:
            raise ValueError("unexpected extra match")
        rotated = sum(recurrent(packets, q) for q in range(1, size)) / max(1, size - 1)
        results.update(older)
        results.update(bound=bound, bound_rotated=rotated)
    if without_extra(trace) != {k: v for k, v in game.items() if k != "suffix"}:
        raise ValueError("observer changed run")
    results.update(bound_runs=int(results["bound"] > 0))
    return results


def replay(args):
    role, seed, files, game = args
    extra = ["--draft", files[2]] if len(files) == 3 else []
    trace = json.loads(
        subprocess.check_output(
            [BINARY, *files[:2], role, str(seed), "trace-eval", "-", *extra]
        )
    )
    result = examine(trace, game)
    p = Pulse(role)
    high = p.target(game) >= p.reference["cut"]
    result.update(runs=1, high=int(high), bound_high=int(high and result["bound_runs"]))
    return result


def audit(label, jobs, dev, verify):
    folder, files = verify(label)
    out = {"actors": list(map(digest, files)), "observer": digest(BINARY), "roles": {}}
    for role in ROLES:
        tasks = []
        counts = Counter()
        for seed in dev:
            (g,) = read(folder / f"{role}-{seed}.gz")
            if g["won"]:
                counts["wins"] += 1
                if aggregate(summary(g))["large_tail"]:
                    tasks.append((role, seed, files, g))
        with ThreadPoolExecutor(jobs) as pool:
            for result in pool.map(replay, tasks):
                counts.update(result)
        out["roles"][role] = counts
        print(label, role, counts, flush=True)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--panel", choices=["span", "relay"], default="relay")
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("labels", nargs="*")
    args = cli.parse_args()
    if args.build:
        build()
    if args.panel == "span":
        from span_trial import DEV, verify
    else:
        from relay_trial import DEV, verify
    for k in args.labels:
        d = audit(k, args.jobs, DEV, verify)
        (ROOT / f"binding-{args.panel}-{k}.json").write_text(
            json.dumps(d, indent=2, allow_nan=False) + "\n"
        )
