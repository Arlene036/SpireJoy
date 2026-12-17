"""Interactive local review of every menu and autonomous episode."""

from functools import partial

from accord_review import mark
from cascade_review import generate
from duet_review import explain, stored
from pivot_trial import DEV, POLICIES, ROOT, actors

if __name__ == "__main__":
    generate(
        ROOT / "report.json",
        root=ROOT,
        labels=POLICIES,
        starts=DEV,
        actor_fn=actors,
        arm="pivot",
        menu_fn=partial(stored, root=ROOT, label="pivot"),
        mark=mark,
        extra=explain,
    )
