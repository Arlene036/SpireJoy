"""Fresh seed comparison of V2 and the frozen retrieval-free upside variant."""

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch

from panel import check
from v2_env import ROLES, ROOT, load, run, store
from v2_train import digest
from v3_ablation import restore_distilled
from v3_data import D
from v3_report import report

CONFIRM = tuple(random.Random(90719).sample(range(25000000, 26000000), 32))
BASE = D / "confirm/v2"
CAND = D / "confirm/upside"


def main():
    check()
    torch.set_num_threads(1)
    player = restore_distilled("upside")
    stamp = digest(ROOT / "blend.pt")
    assert not player.memory

    def one(role, seed, arm):
        file = (BASE if arm == "v2" else CAND) / f"{role}-{seed}.gz"
        if not file.exists():
            if arm == "v2":
                d = run(role, seed, player.parent)
                d["hash"] = stamp
            else:
                d = player.run(role, seed)
            store(file, d)
        d = load(file)
        assert (d["role"], d["seed"]) == (role, seed)
        assert d["hash"] == stamp if arm == "v2" else d["stamp"] == player.stamp
        return arm, role, d["outcome"]

    with ThreadPoolExecutor(max_workers=7) as pool:
        fs = [
            pool.submit(one, c, s, m)
            for s in CONFIRM
            for c in ROLES
            for m in ["v2", "upside"]
        ]
        for i, f in enumerate(as_completed(fs), 1):
            print(i, len(fs), f.result(), flush=True)
    result = report("upside", "confirm", seeds=CONFIRM, folders=(BASE, CAND))
    assert all(r["v3"]["retrieval_changes"] == 0 for r in result.values())
    (D / "upside-confirm.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
