"""Do equal counts on fixed menus also refer to the same decisions?"""

from pathlib import Path

import numpy as np

from g17_collect import OUT, digest, write


def overlap(z):
    choices = {k: np.asarray(v).argmax(1) for k, v in z.items()}
    guide = choices["guide"]
    standard = choices["standard"]
    off = choices["off"]
    a = guide != off
    b = standard != choices["standardOff"]
    heavy = choices["heavy"]
    learned = choices["learned"]
    return {
        "menus": len(a),
        "joint_only": int((a & ~b).sum()),
        "natural_only": int((~a & b).sum()),
        "both": int((a & b).sum()),
        "both_same_choice": int((a & b & (guide == standard)).sum()),
        "neither": int((~a & ~b).sum()),
        "different_full_choices": int((guide != standard).sum()),
        "changed_at_double": int((heavy != off).sum()),
        "double_vs_normal": int((heavy != guide).sum()),
        "new_at_double": int(((heavy != off) & ~a).sum()),
        "reverted_at_double": int(((heavy == off) & a).sum()),
        "undone_by_prior": int(((learned != off) & ~a).sum()),
    }


if __name__ == "__main__":
    file = OUT / "fixed.npz"
    with np.load(file) as z:
        stats = overlap(z)
    write(
        Path("results/graph17-switches.json"), {"paired": stats, "source": digest(file)}
    )
    print(stats)
