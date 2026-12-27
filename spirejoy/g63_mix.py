"""Policy-independent planning controls. Preserve the default rollout exactly."""

import subprocess

from g39_build import WORK, one
from g62_mix import patch as parent

BIN = WORK / "target/release/examples/horizon63"


def patch(src):
    # Use an otherwise unused field only for the additive advisory mode.
    # Keep the thermal scaling, PPO log probs and trace format unchanged.
    return one(
        parent(src),
        "        values.push(best);",
        r"""
        if cfg[7]==4 && cfg[6]>=60 {
            // Clip regret separately within each possible hidden world.
            // Winning in one world does not require winning in every world.
            let peak = *best.iter().max().unwrap();
            let cap = (cfg[6]-60)*12;
            for x in &mut best {
                *x = (*x - peak).max(-cap);
            }
        }
        values.push(best);""",
    )


if __name__ == "__main__":
    f = WORK / "examples/horizon63.rs"
    f.write_text(patch(f.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "horizon63",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
