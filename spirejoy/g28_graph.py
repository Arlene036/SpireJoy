"""Post hoc graph sensitivity with the practice weights held fixed."""

import json
from pathlib import Path
from shutil import copyfile

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import POLICIES, SUBSET, contrast, lock, read, run
from g28_rollout import OUT
from g28_summary import METRICS, summarize27


def export(scale):
    src = POLICIES["practice"]
    dst = OUT / f"scale-{scale}"
    dst.mkdir(exist_ok=True)
    for f in ("build.e2ew", "combat.e2ew"):
        copyfile(src / f, dst / f)
    edges = json.loads((src / "edges.json").read_text())["coefficients"]
    (dst / "edges.json").write_text(
        encode({"coefficients": [v * scale for v in edges]})
    )
    if not all(identity(src)[k] == identity(dst)[k] for k in ("build", "combat")):
        raise ValueError("policy drift")
    POLICIES[dst.name] = dst
    return dst.name


def picks(x):
    return [(a, f, options[j]) for a, f, options, j, _ in x["picks"]]


def main():
    keys = ["practice", export(0), export(2)]
    for k in keys[1:]:
        run(k, 6)
    raw = {k: read(k) for k in keys}
    sub = read("practice-off")
    vocab = load_vocab()
    report = {"locks": {k: lock(k) for k in keys}, "remaining": {}, "combined": {}}
    for h in HEROES:
        if [v for v in raw["scale-0"][h] if v["opening"] in SUBSET] != sub[h]:
            raise ValueError("off branch changed")
        rows = {k: [r for r in raw[k][h] if r["opening"] not in SUBSET] for k in keys}
        report["combined"][h] = {k: summarize27(raw[k][h], vocab) for k in keys}
        report["remaining"][h] = {
            a + "_" + b: {
                "n": len(rows[a]),
                "different": sum(
                    picks(x) != picks(y) for x, y in zip(rows[a], rows[b], strict=True)
                ),
                "delta": contrast(rows[a], rows[b], METRICS),
            }
            for a, b in (("practice", "scale-0"), ("scale-2", "practice"))
        }
    Path("results/graph28-scale.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
