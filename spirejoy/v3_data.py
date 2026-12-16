"""V3 data and splits. No reuse of V2's locked test set."""

import json
import random
from pathlib import Path

from v2_env import ROLES, ROOT, load
from v2_feedback import import_ratings

D = Path("runs/v3")
D.mkdir(exist_ok=True, parents=True)
DEV = tuple(random.Random(3702).sample(range(23000000, 24000000), 16))
TEST = tuple(random.Random(3712).sample(range(24000000, 25000000), 32))


def labels():
    b = json.loads((ROOT / "blend-bank.json").read_text())
    records = json.loads((D / "labels.json").read_text())["feedback"]
    for k, r in records.items():
        c, m, s = b[k]
        d = load(ROOT / f"dev_{m}/{c}-{s}.gz")
        for j, (a, z) in r["choices"].items():
            assert d["path"][int(j)]["selected"] == a
            yield d, int(j), z


if __name__ == "__main__":
    import torch

    from v2_train import generate, restore

    torch.set_num_threads(1)
    if not (D / "labels.json").exists():
        data = import_ratings(
            (Path.home() / "Downloads").glob("spirejoy-v2-blend*.json")
        )
        (D / "labels.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    assert len(list(labels())) == 38
    generate(
        restore("blend"), "blend", [(c, s) for s in DEV + TEST for c in ROLES], False, 7
    )
