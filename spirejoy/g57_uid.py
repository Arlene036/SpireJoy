"""Run the held-out evaluator with instance-matched terminal play boundaries.

Use the existing UID reader transformation only in an isolated evaluation
process. Successful strict-stack matches pop the same object in both readers.
Neither sampling nor the terminal J calculator uses these diagnostics.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g16_overlap import PATCHES
from v8_collect import digest


def install():
    import joyrm

    if any(k in sys.modules for k in ("joyrm.realized", "joyrm.wake")):
        raise ValueError("load diagnostic readers first")
    dest = Path("runs/g57/reader/joyrm")
    dest.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, (old, new) in PATCHES.items():
        src = Path(name)
        data = src.read_text()
        if data.count(old) != 1:
            raise ValueError("unknown reader")
        p = dest / src.name
        changed = data.replace(old, new)
        if not p.exists():
            p.write_text(changed)
        if p.read_text() != changed:
            raise ValueError("reader changed")
        files[name] = [digest(src), digest(p)]
    joyrm.__path__.insert(0, str(dest.resolve()))
    return files


def main(n, files):
    from g26_eval import encode
    from g57_eval import file, jobs, play, read, replay

    k = "swapCombat"
    play(k, n)
    groups = read(k)
    schedule = jobs(k)
    # Independently replay every trajectory with the new reader and compare
    # even those rows produced before the strict stack rejected an overlap.
    counts = 0
    with ProcessPoolExecutor(n) as pool:
        for i, actual in enumerate(pool.map(replay, schedule)):
            _, h, _ = schedule[i]
            if encode(actual) != encode(groups[h][i // 2]):
                raise ValueError(("replay divergence", i))
            counts += 1
            if counts % 500 == 0:
                print("UID replay", counts, flush=True)
    result = {
        "files": files,
        "source": digest(file(k)),
        "replays": counts,
        "code": digest(Path(__file__)),
    }
    Path("results/graph57-reader.json").write_text(
        json.dumps(result, sort_keys=True) + "\n"
    )


if __name__ in ("__main__", "__mp_main__"):
    reader = install()
    if __name__ == "__main__":
        main(int(sys.argv[1]), reader)
