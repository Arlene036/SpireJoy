"""Local-only fixed-menu inspector. Does not load human labels or write feedback."""

import gzip
import json
from pathlib import Path

from pivot_probe import NAMES, policies
from pivot_trial import ROOT
from switch_review import display_menu
from v9_collect import ROLES, digest


def generate():
    import torch

    from v8_fork import TEST, path
    from v8_fork_replay import predict, screens
    from v8_model import N, read_policy

    torch.set_num_threads(2)
    probe = json.loads((ROOT / "probe.json").read_text())
    files = policies()
    if probe["actors"] != {k: digest(p) for k, p in files.items()}:
        raise ValueError("actors do not match fixed-input evaluation")
    nets = {k: read_policy(files[k])[0].eval() for k in NAMES}
    choices = []
    for role in ROLES:
        data = []
        for s in TEST:
            p = path("fork", role, s)
            with gzip.open(p) as f:
                game = json.load(f)
            for (floor, _, _), r in zip(
                game["picks"], screens(p.with_suffix(".screens.gz"), game), strict=True
            ):
                data.append((floor, r))
        predict(nets, [r for _, r in data])
        stats = probe["same"][role]
        if len(data) != stats["menus"]:
            raise ValueError("missing decisions")
        for key in ("instinct", "binary", "prior", "locked"):
            changed = sum(r["rules"] != r[key] for _, r in data)
            if changed != stats["strata"]["pairwise"]["rules_vs_" + key]["changed"]:
                raise ValueError("different comparison")
        for floor, r in data:
            deck, relics, offers = display_menu(r, N.C)
            choices.append(
                {
                    "hero": role,
                    "act": r["act"],
                    "floor": floor,
                    "cards": list(deck.items()),
                    "relics": relics,
                    "offers": offers,
                    "picks": {k: r[k] for k in NAMES},
                }
            )
    template = Path(__file__).with_suffix(".html").read_text()
    content = json.dumps(
        choices, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (ROOT / "choices.html").write_text(template.replace("__MENUS__", content))
    print("verified menus", len(choices))


if __name__ == "__main__":
    generate()
