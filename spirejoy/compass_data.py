"""Immutable extension of the four rollout strata with the two all-action passes."""

import json
import os
from pathlib import Path

from compass_trial import validate_split
from tempo_data import collect_sample
from tempo_reward import Tempo
from tempo_trial import NATURAL, ROOT, actors
from v9_collect import ACTOR, ROLES, digest, read

COVERAGE = Path(
    os.environ.get(
        "SPIREJOY_COVERAGE", Path(__file__).parent / "results" / "tempo-coverage.json"
    )
)


def extension():
    hashes = json.loads(COVERAGE.read_text())
    want = ["sweep", digest(ACTOR), *map(digest, actors("collect")), list(NATURAL)]
    extra = []
    used = set()
    for name in ("depth", "revisit"):
        folder = ROOT / name
        meta = hashes[name]
        if (
            meta["manifest"] != digest(folder / "config.json")
            or json.loads((folder / "config.json").read_text()) != want
            or meta["roots"] != digest(folder / "roots.json")
        ):
            raise ValueError("changed collector or menu plan")
        plan = json.loads((folder / "roots.json").read_text())
        if used & set(plan) or set(plan) != {p.stem for p in folder.glob("*.gz")}:
            raise ValueError("repeated or incomplete menu")
        used.update(plan)
        for key, i in sorted(plan.items()):
            role, index = key.split("-")
            s = int(index)
            path = folder / (key + ".gz")
            old, *prior = read(ROOT / "new" / path.name)
            main, *branches = read(path)
            if (
                role not in ROLES
                or s not in NATURAL
                or main != old
                or any(x["fork"][0] == i for x in prior)
                or not branches
                or any(x["fork"][0] != i for x in branches)
            ):
                raise ValueError("changed trajectory or intervention")
            extra.append((role, s, i, path))
    return extra


def dataset(*, scorer=Tempo, observe_menu=None):
    validate_split()
    extra = extension()
    sample, menus, guards, info = collect_sample(
        scorer=scorer,
        observe_menu=observe_menu,
        additional=[("extension", k, s, path) for k, s, _, path in extra],
        exclude={(k, s, i) for k, s, i, _ in extra},
    )
    if (
        len(extra) != 32
        or len(menus) != 187
        or info["options"] != 753
        or info["draws"] != 7680
        or info["sources"]["extension"]["continuations"] != 128
    ):
        raise ValueError("incomplete paired sample")
    return sample, menus, guards, info
