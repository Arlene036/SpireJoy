"""Post hoc only: did the card CE targets and signed graph contrasts agree?"""

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g53_screen import execute
from g65_panel import paired
from g81_gate import predict
from g83_train import read_net
from g92_signal import labels
from g96_play import ARMS, home, settings, stamp
from g96_schedule import NEW, planfile, planned
from v8_collect import digest
from v9_data import decode

OUT = Path("results/graph96-alignment.json")


def valid_reward(kinds):
    # Some rewards have an extra non-card action, or no legal skip.
    return (
        kinds.count(17) >= 2 and kinds.count(18) <= 1 and not set(kinds) - {17, 18, 19}
    )


def snapshot(job):
    h, s, _kind, cut, sweep = job
    at = len(cut)
    c, e = settings("practice_net", h, s, False)
    e.update(SPIRE_PREFIX62=encode(cut), SPIRE_TRAIL54="1")
    with TemporaryDirectory() as d:
        p = Path(d) / "steps"
        c[5:7] = ["trace-cal", p]
        r = json.loads(execute(c, e).stdout)
        if (
            r["trace54"][:at] != cut
            or r["restart62"] != at
            or r["retry"]
            or r["practice"]
        ):
            raise ValueError("bad prefix")
        (b,) = [x for x in r["kg"] if x[0] == at]
        x = next(x for x in decode(p) if x["index"] == at)
    if sweep != "10" or x["dtype"] != 10 or not valid_reward(list(x["cls_kind"])):
        raise ValueError("not a draft")
    card = x["cls_kind"] == 17
    graph = np.array(b[4]) @ COEFS["strong"]
    return (h, s, at), dict(x, edge=np.zeros_like(b[4], dtype=np.float32)), graph[card]


def contrasts(g, y):
    i, j = np.where(g[:, None] > g[None, :] + 1e-6)
    if not len(i):
        return None
    return float(np.mean(y[i] - y[j]))


def analyze(rows, k, h):
    by_key = {}
    for b in list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))[
        64:
    ]:
        for r in b["outcomes"]:
            if r["hero"] == h and r["phase"] in ("middle", "late", "early"):
                by_key[h, r["opening"], r["at"]] = r
    samples = [(key, x, g) for key, x, g in rows if key[0] == h]
    data = [(None, x) for _, x, _ in samples]
    pred = {}
    for step in (64, 128):
        n = read_net(home(k) / f"step{step}")
        n.mode = ARMS[k].mode
        n.edges.zero_()
        pred[step] = predict(n, data)
    count = Counter()
    groups = defaultdict(list)
    for t, (key, x, g) in enumerate(samples):
        m = by_key[key]
        if m["kinds"] != list(x["cls_kind"]):
            raise ValueError("action drift")
        card = x["cls_kind"] == 17
        count["menus"] += 1
        count["without_skip"] += int(18 not in m["kinds"])
        count["extra_action"] += int(19 in m["kinds"])
        if len(g) < 2 or np.ptp(g) < 1e-6:
            continue
        count["covered"] += 1
        target, _ = labels(m, True)
        if target is None:
            continue
        count["labelled"] += 1
        d = contrasts(g, target.numpy())
        pay = np.array(m["values"]).reshape(4, len(card), 6)[1:, card, :]
        v = contrasts(g, pay[:, :, :2].mean((0, 2)))
        # These suffix-only diagnostics are independently logged, never rewards.
        engine = contrasts(g, pay[:, :, 3].mean(0))
        clear = contrasts(g, pay[:, :, 5].mean(0))
        coverage = contrasts(g, pay[:, :, 4].mean(0))
        win = contrasts(g, pay[:, :, 0].mean(0))
        joy = contrasts(g, pay[:, :, 1].mean(0))
        if abs(v - (win + joy) / 2) > 1e-7:
            raise ValueError("failed decomposition")
        count["pro" if v > 1e-8 else "anti" if v < -1e-8 else "tie"] += 1

        def align(p, t=t, card=card, g=g):
            q = p[t][card]
            return contrasts(g, q / q.sum())

        a = align(pred[64])
        b = align(pred[128])
        groups[key[1]].append([d, v, a, b, b - a, engine, clear, coverage, win, joy])
    if len(samples) != 128 or not groups:
        raise ValueError("missing prefix measurements")
    names = (
        "target_gap",
        "reward_gap",
        "pre_gap",
        "post_gap",
        "shift",
        "engine",
        "short_clear",
        "observed",
        "win",
        "joy",
    )
    a = np.array([np.mean(v, 0) for v in groups.values()])
    return {
        "counts": count,
        "openings": len(groups),
        "effects": {k: paired(v) for k, v in zip(names, a.T, strict=True)},
    }


def jobs(k):
    return [r for b in planned(k)[64:] for i, r in enumerate(b) if i % 8 in (5, 6)]


def main():
    torch.set_num_threads(1)
    a, b = [sorted(jobs(k)) for k in NEW]
    if a != b or len({(s, len(cut)) for _, s, _, cut, _ in a}) != 256:
        raise ValueError("mismatch")
    with torch.no_grad(), ThreadPoolExecutor(3) as pool:
        data = list(pool.map(snapshot, a))
        result = {
            "source": digest(Path(__file__)),
            "actors": {k: stamp(k) for k in (*NEW, "practice_net")},
            "logs": {k: digest(home(k) / "train.jsonl") for k in NEW},
            "plans": {k: digest(planfile(k)) for k in NEW},
            "groups": {h: {k: analyze(data, k, h) for k in NEW} for h in HEROES},
        }
    OUT.write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
