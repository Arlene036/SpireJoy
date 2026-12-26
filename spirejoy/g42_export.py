"""Verify the frozen build path and retain its exact parent bytes for inference."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode, identity
from g42_bank import OUT, PRE
from g42_config import STEPS, private

FROZEN = OUT / "frozen/export"


def raw(arm):
    return OUT / arm / f"step{STEPS}"


def check():
    import torch

    from g35_stage_audit import state
    from g41_resume import make

    # E2EW serializes both action heads in each export. The combat head in
    # build.e2ew is unused. Restore its parent copy to check the entire file.
    net, _ = make()
    parent = state(PRE)
    updated = state(raw("combat"))
    changed = {k for k, v in updated.items() if not torch.equal(parent[k], v)}
    if not changed or any(not private(k) for k in changed):
        raise ValueError("noncombat parameters changed")
    if (
        identity(raw("combat"))
        != json.loads((OUT / "combat/complete.json").read_text())["model"]
    ):
        raise ValueError("unverified checkpoint")
    with TemporaryDirectory() as tmp:
        net.load_state_dict(updated)
        if net.export(Path(tmp)) != identity(raw("combat")):
            raise ValueError("inconsistent tensors")
        net.load_state_dict(
            {
                k: (parent[k] if k.startswith("base.head_combat.") else v)
                for k, v in updated.items()
            }
        )
        if net.export(Path(tmp))["build"] != identity(PRE)["build"]:
            raise ValueError("build path changed")
    return {**identity(raw("combat")), "build": identity(PRE)["build"]}


def export():
    expected = check()
    FROZEN.mkdir(parents=True, exist_ok=True)
    for f in ("build.e2ew", "combat.e2ew", "scratch.pt", "edges.json", "off.json"):
        shutil.copyfile((PRE if f == "build.e2ew" else raw("combat")) / f, FROZEN / f)
    if identity(FROZEN) != expected:
        raise ValueError("hybrid export mismatch")
    (FROZEN.parent / "complete.json").write_text(encode({"model": expected}))


if __name__ == "__main__":
    export()
