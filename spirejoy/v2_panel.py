"""Resumable paired A10 evaluation. Branch only at the first disagreement."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import torch

from panel import check
from v2_env import DEV, ROLES, ROOT, TEST, load, run, store
from v2_report import report
from v2_train import actor_for, digest, restore


def evaluate(name, n=1000, workers=7, verify=False):
    check()
    torch.set_num_threads(1)
    net = restore(name).eval()
    policy = actor_for(net)
    folder = ROOT / f"test_{name}"
    stamp = digest(ROOT / f"{name}.pt")

    def one(c, s):
        ref = ROOT / f"test_base/{c}-{s}.gz"
        dest = folder / f"{c}-{s}.gz"
        if not (ref.exists() and dest.exists()):
            for attempt in range(3):
                try:
                    m = run(c, s, policy, paired=True)
                    break
                except (OSError, RuntimeError, json.JSONDecodeError) as err:
                    print("retry", c, s, attempt, str(err), flush=True)
                    if attempt == 2:
                        raise
            b = m.pop("reference")
            m["hash"] = stamp
            if verify:
                for version, x in (("base", b), (name, m)):
                    old = load(ROOT / f"dev_{version}/{c}-{s}.gz")
                    for k in ("deck", "outcome", "trace"):
                        assert old[k] == x[k], (version, c, s, k)
                return c, s, b["outcome"], m["outcome"]
            if ref.exists():
                assert load(ref)["trace"] == b["trace"]
            else:
                store(ref, b)
            store(dest, m)
        b = load(ref)
        m = load(dest)
        assert m["hash"] == stamp and (m["seed"], m["role"]) == (s, c) == (
            b["seed"],
            b["role"],
        )
        return c, s, b["outcome"], m["outcome"]

    jobs = [(c, s) for s in (DEV if verify else TEST)[:n] for c in ROLES]
    now = time.monotonic()
    done = 0
    with ThreadPoolExecutor(workers) as executor:
        future = [executor.submit(one, *job) for job in jobs]
        for f in as_completed(future):
            done += 1
            print(
                datetime.now().isoformat(timespec="seconds"),
                done,
                len(jobs),
                f.result(),
                flush=True,
            )
            if not verify and (done % 10 == 0 or done == len(jobs)):
                out = {
                    "version": name,
                    "digest": stamp,
                    "complete": done,
                    "total": len(jobs),
                    "elapsed": time.monotonic() - now,
                    "updated": datetime.now().isoformat(timespec="seconds"),
                }
                temp = ROOT / f"{name}.progress.tmp"
                temp.write_text(json.dumps(out, indent=2))
                temp.replace(ROOT / f"{name}.progress.json")
            if not verify and (done in (32, 128, 512, 1024, 1536) or done == len(jobs)):
                r = report(name, "test", n)
                print(json.dumps(r), flush=True)
    if not verify:
        assert all(r[c]["base"]["n"] == n for c in ROLES)


if __name__ == "__main__":
    evaluate(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "--verify" in sys.argv)
