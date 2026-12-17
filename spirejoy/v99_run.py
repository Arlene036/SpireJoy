"""Compare ranking at fixed logit spread to unconstrained ranking on the same batch."""

import fcntl
from pathlib import Path
from time import monotonic

import torch

from v9_run import done
from v98_pooled import run as pooled
from v98_run import MODEL as CONTROL
from v98_run import OUT as PREV
from v98_run import assess, train
from v98_scale import run as scale
from v99_draft import run as transfer

OUT = Path("runs/v99")
MODEL = OUT / "V9"


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "fit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not done(CONTROL) or not (PREV / "audit.json").exists():
            raise ValueError("missing four-epoch control")
        if not done(MODEL):
            start = monotonic()
            train(out=OUT, fix_spread=True)
            print("training seconds", monotonic() - start, flush=True)
        start = monotonic()
        if not (OUT / "draft.json").exists():
            transfer(CONTROL, MODEL, OUT)
        if not (OUT / "audit.json").exists():
            assess(out=OUT, prev=PREV, name="V9.9", anchor="V9.8")
        if not (OUT / "scale.json").exists():
            scale(CONTROL, MODEL, OUT, "V9.9")
        pooled(OUT, CONTROL, MODEL, "V9.8", "V9.9")
        print("assessment seconds", monotonic() - start, flush=True)


if __name__ == "__main__":
    main()
