"""Post hoc. Replace just one sampled choice by the highest-scoring action."""

from pathlib import Path

from g26_eval import HEROES, encode
from g59_rank import diagnostic
from g60_bank import rows
from g60_policy import BASE
from v8_collect import digest


def main():
    samples = list(rows("hold"))
    out = {"panel": digest(BASE / "hold/complete.json"), "code": digest(Path(__file__))}
    for h in HEROES:
        out[h] = {
            k: diagnostic([r for r in samples if r["hero"] == h and r["kind"] == k])
            for k in ("combat", "draft", "late", "cb_late")
        }
    Path("results/graph60-rank.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
