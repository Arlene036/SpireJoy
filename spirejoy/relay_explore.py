"""Natural on-policy exploration pilot. Same openings, actor and combat RNG.

Change only the distribution at reward menus. Keep both the pre-mixture
distribution and the actual sampled distribution. Never use card identity.
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from axis_rollout import OPENINGS, actors
from flux_observe import PIN
from horizon_collect import WORK
from prism_cache import verify_draws
from prism_forks import MAX_PROB
from relay_trace import snapshots
from v9_collect import ROLES, collect, digest, read
from v9_data import decode

ROOT = Path("runs/relay/exploration")
BINARY = WORK / "target/release/examples/relay_explore"
EPS = 0.20


def mixed(z):
    x = np.asarray(z, float)
    if x.ndim != 1 or len(x) < 1 or not np.isfinite(x).all():
        raise ValueError("invalid menu")
    p = np.exp(x - x.max())
    p /= p.sum()
    return p, (1 - EPS) * p + EPS / len(x)


def build():
    original = WORK / "examples/prism.rs"
    if digest(original) != PIN:
        raise ValueError("unexpected base collector")
    text = snapshots(original.read_text())
    for old, new in [
        (
            "let mut heated = vec![];",
            "let mut heated = vec![];let mut base_draft=vec![];",
        ),
        ('"heated":heated,', '"base_draft":base_draft,"heated":heated,'),
        (
            "let mut roots = BTreeMap::new();",
            "DETAIL.set(true); let mut roots = BTreeMap::new();",
        ),
        (
            "fights_at_decision.push(if row.is_combat {",
            f"""
                if d.dtype==dt::CARD_REWARD {{
                    base_draft.push((writer.count,z.clone()));
                    let eps={EPS}f64;
                    let floor=eps/z.len() as f64;
                    z=softmax(&z).into_iter().map(|p|((1.-eps)*p+floor).ln() as f32).collect();
                }}
                fights_at_decision.push(if row.is_combat {{""",
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("changed collection contract")
        text = text.replace(old, new)
    path = WORK / "examples/relay_explore.rs"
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
            "relay_explore",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def audit(weights):
    meta = ["train", *map(digest, [BINARY, *weights]), list(OPENINGS)]
    if json.loads((ROOT / "config.json").read_text()) != meta:
        raise ValueError("different sampling process")
    data = {}
    for role in ROLES:
        counts = Counter()
        for s in OPENINGS:
            path = ROOT / f"{role}-{s}.gz"
            (game,) = read(path)
            rows = list(decode(path.with_suffix(".bin")))
            if (
                game["start"]
                or game["end"] != len(rows)
                or path.with_suffix(".bin.h").stat().st_size != len(rows) * 1028
            ):
                raise ValueError("incomplete trajectory")
            routes, _ = verify_draws(role, s, rows, game)
            ids = np.flatnonzero(routes == 0)
            entered = False
            for i, (j, logits) in zip(ids, game["base_draft"], strict=True):
                row = rows[i]
                p, q = mixed(logits)
                if (
                    i != j
                    or len(p) != row["n_classes"]
                    or not np.allclose(np.log(q), row["logits"], atol=1e-6, rtol=0)
                ):
                    raise ValueError("different behavior policy")
                if len(p) == 1:
                    continue
                a = row["a"]
                chosen = p[a] < MAX_PROB
                entered |= bool(chosen)
                counts.update(
                    menus=1,
                    options=len(p),
                    rare=int((p < MAX_PROB).sum()),
                    rare_selected=int(chosen),
                    deviations=int(a != p.argmax()),
                )
            counts.update(
                games=1,
                wins=int(game["won"]),
                rare_runs=int(entered),
                rare_wins=int(entered and game["won"]),
            )
        data[role] = counts
    return {"roles": data, "program": meta[1], "actors": meta[2:5], "epsilon": EPS}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--build", action="store_true")
    a = cli.parse_args()
    if a.build:
        build()
    files = actors("binary")
    collect(ROOT, files[:2], OPENINGS, "train", a.jobs, actor=BINARY, draft=files[2])
    result = audit(files)
    (ROOT / "audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["roles"])
