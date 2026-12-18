"""Check how far the same two reward changes travel under both Combat decays."""

import json
from pathlib import Path

from v923_credit import run


def verify(reference, treatment):
    for block in ("A", "B"):
        for score in ("mean_effect", "mean_curve"):
            for role in ("Ironclad", "Silent"):
                a = reference[block][score][role]
                b = treatment[block][score][role]
                if a["build"] != b["build"]:
                    raise ValueError("unexpected Build target change")
                for k in ("rows", "weight"):
                    if a["combat"][k] != b["combat"][k]:
                        raise ValueError("different Combat sample budget")
                # Only the last continuous Combat segment can see a terminal
                # delta directly. Its magnitude is attenuated by lambda ** d.
                if (
                    a["combat"]["mean_abs_delta_J_adv"]
                    > b["combat"]["mean_abs_delta_J_adv"] + 1e-10
                ):
                    raise ValueError("inconsistent terminal sensitivity")


if __name__ == "__main__":
    from v921_run import write

    control = json.loads(Path("results/v923-credit.json").read_text())
    treatment = run(combat_lam=1.0)
    verify(control, treatment)
    write(Path("runs/v926/credit.json"), treatment)
