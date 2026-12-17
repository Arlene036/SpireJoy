"""Compare the first and fourth epoch under fixed, independently defined labels."""

import json

import torch

from v8_model import read_policy
from v9_collect import weights
from v9_run import done
from v95_transfer import ARCHIVE, audit
from v98_run import CONTROL, MODEL, OUT, PREV


@torch.no_grad()
def run(control=CONTROL, model_dir=MODEL, dest=OUT):
    if not done(control) or not done(model_dir):
        raise ValueError("missing model")
    models = [read_policy(weights(p)[0])[0].eval() for p in (control, model_dir)]
    results = {
        "training": audit(PREV / "train", models, True, expected_mode="explore4_all"),
        "historical_disjoint": audit(ARCHIVE / "train", models, False),
    }
    for model in (model_dir, control):
        if (
            sum(c["pairs"] for c in results["training"].values())
            != json.loads((model / "summary.json").read_text())["ranking"]["pairs"]
        ):
            raise ValueError("incorrect training comparisons")
    (dest / "transfer.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(results)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
