"""Check search, graph, temperature and navigation on sampled actions and fixed menus."""

from pathlib import Path
from unittest.mock import patch

import torch

import g89_audit
import g91_audit as choices
import g103_audit as sampling
import g104_audit as panel
from g26_eval import HEROES, encode
from g89_audit import panel as offers
from g89_audit import sample as trace
from g98_audit import repaired
from g122_gain import adjusted
from g127_play import ARMS, NEW, REF, folder, gains, settings, stamp
from v8_collect import digest


def sample(k, hero, seed, run):
    # The trace reader uses the "_net" suffix to require zero search probes.
    # Keep the actual configuration keyed by the original registered actor.
    label = k + "_net" if ARMS[k].horizon == "none" else k
    with patch.object(g89_audit, "offset", lambda scores: adjusted(scores, gains(k))):
        yield from trace(label, hero, seed, lambda _, *args: run(k, *args))


def main():
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "heroes": {},
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g104_audit.py",
                "g103_audit.py",
                "g98_audit.py",
                "g91_audit.py",
                "g89_audit.py",
                "results/graph89-panel.json",
                "g69_policy.py",
                "g122_gain.py",
            )
        },
    }
    with (
        torch.no_grad(),
        patch.multiple(
            panel,
            ARMS={
                **ARMS,
                "off": ARMS["joint"]._replace(graph=0),
                "boost": ARMS["joint"]._replace(graph=4),
            },
            folder=folder,
        ),
        patch.multiple(
            sampling,
            actor=panel.actor,
            sample=sample,
            ARMS=ARMS,
            settings=settings,
            stamp=stamp,
            COLD=ARMS,
            SWAPS={},
            corrected=lambda k: ARMS[k].arm not in REF,
        ),
        patch.multiple(choices, actor=panel.actor, KEYS=("parent", "legacy", *NEW)),
    ):
        out["parity"] = {}
        for k in ARMS:
            out["parity"][k] = sampling.validate(k)
            print(k, "ok", flush=True)
        for h in HEROES:
            rows = offers(h)
            draft = choices.draft([(m, repaired(r)) for m, r in rows])
            draft["actors"].pop("base")
            out["heroes"][h] = {"draft": draft}
    Path("results/graph127-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
