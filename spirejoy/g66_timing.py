"""Change only when the win term is active. Restarts from batch one."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g26_train import checkpoint
from g62_schedule import stamp
from g64_collect import collect
from g64_schedule import get
from g65_policy import PRE
from g65_schedule import schedule, tasks
from g66_train import BASE, batch_record, learner, lock, step
from v8_collect import digest


def main(k, n):
    if k not in ("timing", "joint", "binary"):
        raise ValueError(k)
    arm = "win" if k == "binary" else "full"
    model, opt = learner(arm)
    plan = schedule(get())
    root = BASE / k
    root.mkdir(exist_ok=False)
    f = root / "current"
    src = lock()
    init = checkpoint(model, root / "step0")
    with ThreadPoolExecutor(n) as pool, (root / "train.jsonl").open("x") as log:
        for i in range(32):
            key = model.export(f)
            data = list(pool.map(collect, tasks(arm, f, plan, i + PRE)))
            stats = step(model, opt, data, arm, k == "timing" and i < 16)
            r = batch_record(data, key, i, stats)
            print(encode(r), file=log, flush=True)
            if (i + 1) % 4 == 0:
                print(k, i + 1, len(r["signals"]), stats["steps"], flush=True)
            if i == 15:
                checkpoint(model, root / "step16")
    final = checkpoint(model, root / "step32")
    if src != lock():
        raise ValueError("changed training inputs")
    m = {
        "key": k,
        "init": init,
        "schedule": stamp(plan[PRE : PRE + 32]),
        "history": digest(root / "train.jsonl"),
        "source": digest(Path("GRAPH66_TIMING.md")),
        "weights": final,
        "rules": digest(Path("joyrm/settled30.py")),
        "code": digest(Path(__file__)),
        "optimizer": digest(Path("g66_train.py")),
    }
    (root / "training.json").write_text(encode(m))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
