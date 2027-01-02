"""Same-menu changes in concentration from prompt search on the primary actor's path."""

import json
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import g140_play as play
from g26_eval import HEROES, encode
from g53_screen import execute
from g56_policy import offset
from g129_startup import softmax
from v8_collect import digest
from v9_data import decode


def metrics(z, ref):
    p = softmax(z)
    q = softmax(ref)
    return Counter(
        menus=1,
        extreme=int(p.max() >= 0.995),
        switch=int(p.argmax() != q.argmax()),
        entropy=float(-p @ np.log(p.clip(1e-300))),
        tv=float(0.5 * abs(p - q).sum()),
        top=float(p.max()),
    )


def sample(job):
    k, h, s = job
    cmd, env = play.settings(k, h, s, False)
    with TemporaryDirectory() as tmp:
        f = Path(tmp) / "states"
        cmd[5:7] = ["trace-cal", f]
        g = json.loads(execute(cmd, env).stdout)
        if (
            g["bosses"]
            != json.loads(zlib.decompress(play.path(k, h, s).read_bytes()))["bosses"]
        ):
            raise ValueError("wrong path")
        table = {b[0]: b[5] for b in g["probes51"]}
        stats = defaultdict(Counter)
        for r in decode(f):
            if r["n_classes"] < 2:
                continue
            z = np.asarray(r["logits"], dtype=float)
            if not r["is_combat"]:
                stats["draft" if r["dtype"] == 10 else "other"].update(metrics(z, z))
                continue
            prompt = r["dtype"] == 2
            a = "prompt" if prompt else "play"
            delta = offset(table.pop(r["index"])).astype(float) / 0.30
            raw = z - (0.25 if prompt else 1.0) * delta
            for scale in (0.0, 0.1, 0.25, 1.0):
                stats[a + "/" + str(scale)].update(metrics(raw + scale * delta, raw))
            stats[a + "/new_vs_normal"].update(metrics(raw + 0.25 * delta, raw + delta))
        if table:
            raise ValueError("missing search")
        return h, stats


def main(workers):
    starts = [s for i, s in enumerate(play.TEST) if i % 250 < 32]
    out = {h: defaultdict(Counter) for h in HEROES}
    with ProcessPoolExecutor(workers) as pool:
        for h, stats in pool.map(
            sample, [("joint", h, s) for h in HEROES for s in starts]
        ):
            for name, vals in stats.items():
                out[h][name].update(vals)
    for h, v in out.items():
        for a in ("play", "prompt"):
            print(
                h,
                a,
                [
                    (k, c["menus"], c["extreme"], c["switch"])
                    for k, c in v.items()
                    if k.startswith(a)
                ],
            )
    files = [
        "g140_strength.py",
        "g140_play.py",
        "g56_policy.py",
        "g129_startup.py",
        "v9_data.py",
        play.file("joint"),
    ]
    doc = {
        "source": {str(p): digest(Path(p)) for p in files},
        "actors": {"joint": play.stamp("joint")},
        "openings": starts,
        "totals": out,
    }
    Path("results/graph140-strength.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
