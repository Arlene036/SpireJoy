"""Use the same event definitions on the two added controls. No shared-actor comparison."""

from g11_eval import wait_for
from g15_eval import evidence
from g16_matched import EVAL, KEY, relation
from g16_run import TEST, config

if __name__ == "__main__":
    wait_for(EVAL / "relation.json")
    evidence(
        arms=(KEY, "zero"),
        panel=TEST,
        folder=EVAL.parent,
        switches=(),
        relation=lambda k: relation() if k == KEY else config(k),
        edition="16-secondary",
    )
