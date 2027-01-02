"""Produce matched outcome and action tables using the unchanged evaluation protocol."""

from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import json

import g130_report as prev
import g131_play as play
from g26_eval import encode
from v8_collect import digest

PRIMARY = "mixed"
AUX = (
    "audit",
    "training",
    "events",
    "diagnostics",
    "opportunity",
    "entry",
    "ties",
    "recheck",
    "examples",
    "swap",
)


def file(tag=""):
    return Path(f"results/graph131{tag}.json")


def read(tag):
    return json.loads(file(tag).read_text())


def save(tag, doc):
    if not tag:
        doc["code"].update(
            {
                p.name: digest(p)
                for p in sorted(Path().glob("g131_*.py"))
                if p.name != "g131_release.py"
            }
        )
        if doc["primary"] != PRIMARY or set(doc["files"]) != set(play.ARMS):
            raise ValueError("wrong evaluation policy")
        doc["joint_metrics"] = {}
        for key in play.ARMS:
            rows = json.loads((play.BASE / f"{key}-battles.json").read_text())[
                "samples"
            ]
            for h in prev.HEROES:
                data = [r for hero, _, r in rows if h == hero]
                if len(data) != len(play.TEST):
                    raise ValueError("incomplete cohort")
                doc["joint_metrics"].setdefault(h, {})[key] = {
                    k: sum(r.get(k, 0) for r in data)
                    for k in (
                        "second_theme_entered",
                        "second_theme_two_fights",
                        "second_theme_twice",
                        "second_theme_two_wins",
                        "second_energy_twice",
                        "second_energy_two_wins",
                        "all_theme_twice",
                        "all_theme_two_wins",
                        "all_energy_twice",
                        "all_energy_two_wins",
                    )
                }
    p = file(tag)
    p.write_text(encode(doc) + "\n")
    return digest(p)


def example_distributions():
    """Report graph ablations at every post hoc replicating menu."""
    from g131_diagnostics import Counter, fit, logits, read_net, torch, unpack

    torch.set_num_threads(1)
    nets = {
        k: read_net(play.folder(play.ARMS[k]))
        for k in ("parent", "mixed", "solo", "dense")
    }
    cases = read("-recheck")
    if cases["hold"] != digest(fit.bank.mark("hold")) or any(
        a != play.stamp(k) for k, a in cases["actors"].items()
    ):
        raise ValueError("stale example")
    selected = [
        r
        for r in fit.bank.records("hold")
        if r["tag"] == "draft" and r["values"][..., 6].any()
    ]
    out = []
    with torch.no_grad():
        for r, example in zip(selected, cases["cases"], strict=True):
            fit.cache([r], nets["parent"], Counter())
            args, _, pad = unpack([r["case"]])
            m = fit.bank.src.read(
                fit.bank.src.entry(("hold", r["hero"], r["opening"]))
            )["menus"]["draft"]
            if (
                r["hero"] != example["hero"]
                or len(example["options"]) != r["n_classes"]
            ):
                raise ValueError("example order")
            row = {
                "floor": m["options"][1],
                "hero": r["hero"],
                "options": example["options"],
            }
            for name, net in nets.items():
                row[name] = {
                    str(g): logits(net, *args[:-1], args[-1] * g, False)
                    .masked_fill(pad, -1e7)
                    .double()
                    .softmax(1)[0, : r["n_classes"]]
                    .tolist()
                    for g in (0, 1, 4)
                }
            out.append(row)
    save("-examples", {"menus": out, "link": digest(file("-recheck"))})


def main():
    example_distributions()
    with patch.multiple(
        prev,
        play=play,
        PRIMARY=PRIMARY,
        KEYS=("parent", "dense", *play.NEW),
        AUX=AUX,
        read=read,
        save=save,
        file=file,
    ):
        prev.main()


if __name__ == "__main__":
    main()
