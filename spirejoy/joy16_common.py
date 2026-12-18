"""Same-judge audit on a fixed subset. Losses already have a known zero payment."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from joy16_eval import PANELS, actors, check
from joy16_observe import BINARY, ROOT
from joy16_replay import strip
from joyrm.joy16 import Joy16RewardModel
from v9_collect import ROLES, digest, read

N = 16
CACHE = ROOT / "common"


def schedule():
    for panel, starts in PANELS.items():
        for s in starts[:N]:
            for h in ROLES:
                yield panel, h, s


def restore(item):
    panel, h, s = item
    (old,) = read(check(panel, "binary") / f"{h}-{s}.gz")
    if not old["won"]:
        return None
    b, c, d = actors("binary")
    sig = list(map(digest, [BINARY, b, c, d]))
    f = CACHE / f"{h}-{s}.gz"
    if f.exists():
        first, g = read(f)
        if first != sig:
            raise ValueError("different baseline replay")
    else:
        raw = subprocess.check_output(
            [BINARY, b, c, h, str(s), "trace-eval", "-", "--draft", d]
        )
        g = json.loads(raw)
    if strip(g) != old:
        raise ValueError("different baseline trajectory")
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress((json.dumps(sig) + "\n").encode() + raw, mtime=0))
        tmp.replace(f)
    return g


def compare():
    import numpy as np

    CACHE.mkdir(parents=True, exist_ok=True)
    rm = Joy16RewardModel()
    rows = []
    for item in schedule():
        panel, h, s = item
        g = restore(item)
        (candidate,) = read(check(panel, "joy16") / f"{h}-{s}.gz")
        rows.append(
            [float(rm.evaluate(x)["reward"]) if x else 0.0 for x in (g, candidate)]
        )
    z = np.array(rows).reshape(len(PANELS), N, len(ROLES), 2)
    diff = z[..., 1] - z[..., 0]
    rng = np.random.default_rng(1607)
    sample = np.stack([x[rng.integers(0, N, (5000, N))] for x in diff], axis=1)
    return {
        "first_per_panel_role": N,
        "order": ["binary", "joy16"],
        "wins": (z > 0).sum(axis=(0, 1)).tolist(),
        "role_order": list(ROLES),
        "mean_per_start": z.mean(axis=(0, 1)).tolist(),
        "pooled": z.mean(axis=(0, 1, 2)).tolist(),
        "paired": [
            float(diff.mean()),
            *np.quantile(sample.mean(axis=(1, 2, 3)), [0.025, 0.975]).tolist(),
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=2)
    a = cli.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    actors("binary")
    with ThreadPoolExecutor(a.jobs) as pool:
        for i, g in enumerate(pool.map(restore, schedule())):
            print(i + 1, bool(g), flush=True)
