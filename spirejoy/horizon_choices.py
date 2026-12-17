"""Read-only paired choice diagnostics. Named cards enter here after training."""

import gzip
import json
from pathlib import Path

from horizon_collect import ROOT
from horizon_trial import validate
from soft_fit import actor_files
from switch_collect import ALT
from switch_review import display_menu
from tempo_probe import observe
from v9_collect import ROLES, digest

LABELS = {
    "rules": "Horizon",
    "binary": "纯胜负",
    "finale": "只看末幕",
    "instinct": "原版 Instinct",
    "parent": "训练起点",
    "duet": "Duet",
    "pivot": "Pivot",
}


def files():
    return {
        key: (
            actor_files(ALT)[-1]
            if key == "parent"
            else validate("horizon" if key == "rules" else key)[1][-1]
        )
        for key in LABELS
    }


def render(choices):
    template = Path("pivot_choices.html").read_text()
    old = next(t for t in template.splitlines() if t.startswith("const names="))
    template = template.replace("PIVOT", "HORIZON").replace("与 Pivot", "与 Horizon")
    template = template.replace(
        old, "const names=" + json.dumps(LABELS, ensure_ascii=False)
    )
    template = template.replace(
        '<option value="locked">Fixed</option><option value="prior">Duet</option>',
        "".join(
            f'<option value="{k}">{LABELS[k]}</option>'
            for k in ("finale", "parent", "duet", "pivot")
        ),
    )
    if 'value="locked"' in template or 'value="finale"' not in template:
        raise ValueError("changed menu template")
    body = json.dumps(
        choices, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    return template.replace("__MENUS__", body)


def generate():
    import torch

    from v8_fork import TEST, path
    from v8_fork_replay import predict, screens
    from v8_model import N, read_policy

    torch.set_num_threads(2)
    paths = files()
    nets = {k: read_policy(p)[0].eval() for k, p in paths.items()}
    out = {"weights": {k: digest(p) for k, p in paths.items()}, "roles": {}}
    choices = []
    for role in ROLES:
        data = []
        for s in TEST:
            p = path("fork", role, s)
            with gzip.open(p) as f:
                g = json.load(f)
            for (floor, _, _), r in zip(
                g["picks"], screens(p.with_suffix(".screens.gz"), g), strict=True
            ):
                data.append((floor, r))
        rows = [r for _, r in data]
        predict(nets, rows)
        stats = observe(role, rows, nets)
        stats["menus"] = len(rows)
        stats["tv"] = {
            k: sum(
                sum(abs(a - b) for a, b in zip(r["rules_p"], r[k + "_p"], strict=True))
                for r in rows
            )
            / (2 * len(rows))
            for k in nets
        }
        out["roles"][role] = stats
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
                    "picks": {k: r[k] for k in nets},
                }
            )
    (ROOT / "choices.html").write_text(render(choices))
    (ROOT / "choices.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print("paired menus", len(choices))


if __name__ == "__main__":
    generate()
