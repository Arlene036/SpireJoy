"""Rank-only graph intervention. Separate executable, no effects on earlier cells."""

import subprocess
from pathlib import Path

import numpy as np

from kg_build import BUILD, CHECKED, digest, replace

RANKED = CHECKED.with_name("ranked")
RULE = Path("knowledge/rank.rs")


def build():
    src = (BUILD / "examples/checked.rs").read_text()
    out = replace(
        src,
        [
            (
                "kg.apply(writer.count, &offers, &mut z);",
                """let raw = z.clone();
                    kg.apply(writer.count, &offers, &mut z);
                    rank_only(&raw, &mut z, &offers, mode == "cal");""",
            )
        ],
    )
    path = BUILD / "examples/ranked.rs"
    path.write_text(out + "\n" + RULE.read_text())
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--example",
            "ranked",
            "-j",
            "4",
        ],
        cwd=BUILD,
        check=True,
    )
    print(digest(RANKED))


def rank(raw, offsets, offers, sample):
    kinds = [k for k, _ in offers]
    m = kinds.count(17)
    if kinds != [17] * m + [18] * (len(kinds) - m):
        raise ValueError("unsupported actions")
    out = raw + offsets
    if m and m < len(raw) and np.any(offsets):

        def norm(x):
            z = x[:m].astype(float)
            return 1.5 * np.logaddexp.reduce(z / 1.5) if sample else z.max()

        out = out.astype(float)
        out[:m] += norm(raw) - norm(out)
    return out / (1.5 if sample else 1)


if __name__ == "__main__":
    build()


def ranked_logits(z, b):
    """Differentiable conditional distribution with the original take mass."""
    import torch

    card = b["legal"] & (b["kind"] == 17)
    pushed = z + b["offset"] / b["temp"][:, None]
    if b["route"] != 0:
        return z

    def norm(x):
        return torch.logsumexp(x.masked_fill(~card, -1e7), dim=1, keepdim=True)

    shift = norm(pushed) - norm(z)
    keep_skip = (b["legal"] & ~card).any(dim=1, keepdim=True)
    return torch.where(card, pushed - shift * keep_skip, z).masked_fill(
        ~b["legal"], -1e7
    )
