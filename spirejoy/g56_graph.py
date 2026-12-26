"""Additional matched training ablation of the static draft prior, in a fresh process."""

import sys
from pathlib import Path
from unittest.mock import patch

from g26_eval import encode
from g27_graph import COEFS
from g56_policy import ARMS, BASE, path
from v8_collect import digest


def train(n):
    from g56_train import run

    own = digest(Path(__file__))
    # Use the exact locked trainer. Only the ten fixed coefficients change.
    with patch.dict(ARMS, blind="both"), patch.dict(COEFS, strong=COEFS["blind"]):
        run("blind", n)
    if own != digest(Path(__file__)):
        raise ValueError("source changed")
    root = BASE / "blind"
    (root / "ablation.json").write_text(
        encode(
            {
                "code": own,
                "history": digest(root / "training.json"),
                "prior": digest(path("blind", 0) / "edges.json"),
            }
        )
    )


if __name__ == "__main__":
    train(int(sys.argv[1]))
