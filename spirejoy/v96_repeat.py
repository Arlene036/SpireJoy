"""Run the second paired validation panel, reusing verified reference games."""

import fcntl
import json
from time import monotonic

from v9_collect import ACTOR, PARENT, ROLES, collect, digest, weights
from v9_run import done
from v95_repeat import DEST as ARCHIVE
from v95_repeat import NEW, check_panel
from v96_run import CONTROL, MODEL, OUT


def existing(folder, model):
    spec = json.loads((folder / "config.json").read_text())
    if spec != ["eval", digest(ACTOR), *map(digest, weights(model)), list(NEW)]:
        raise ValueError("different simulator, policy or starts")
    return [(r, s, folder / f"{r}-{s}.gz") for s in NEW for r in ROLES]


def run(root, name, model, controls, anchor, *, jobs=5):
    from v9_eval import report

    dest = root / "repeat"
    check_panel()
    if not (root / "evaluated").exists() or not done(model):
        raise ValueError("missing policy evaluation")
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "repeat.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / "evaluated").exists():
            return
        start = monotonic()
        paths = {k: existing(p, m) for k, (p, m) in controls.items()}
        if anchor not in paths or name in paths:
            raise ValueError("invalid anchor or duplicate policy")
        collect(dest / name, weights(model), NEW, "eval", jobs)
        paths[name] = existing(dest / name, model)
        report(paths, dest / "paired", anchor=anchor)
        (dest / "evaluated").write_text("ok\n")
        print("elapsed", monotonic() - start, flush=True)


if __name__ == "__main__":
    run(
        OUT,
        "V9.6",
        MODEL,
        {"V8-B": (ARCHIVE / "V8-B", PARENT), "V9.5": (ARCHIVE / "V9.5", CONTROL)},
        "V9.5",
    )
