"""Reconstruct action exposure and ranking comparisons after all weights are locked."""

import json

from compass_data import dataset
from compass_fit import check_pairs
from compass_trial import ARMS, ROOT, actors
from tempo_audit import audit
from tempo_trial import actors as parent


def run():
    trained = check_pairs()
    results = audit(
        data=dataset,
        trained=trained,
        objectives={a: obj for a, (obj, _) in ARMS.items()},
        files=lambda label: parent("start") if label == "start" else actors(label),
    )
    results["hashes"] = {k: m["actors"][2] for k, m in trained.items()}
    (ROOT / "evidence.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
