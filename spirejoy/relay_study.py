"""Review existing policies before interpreting the second update.

Public output is aggregate-only. The two objective controls in the older
Span panel are a separate experiment from the ongoing second update.
"""

import argparse
import json
from pathlib import Path

from relay_cache import ROOT
from relay_engine import audit, profile
from relay_recheck import check
from span_data import ROOT as PRIOR
from span_trial import DEV, verify
from v9_collect import CAL, ROLES, digest
from v9_collect import ROOT as SIM
from vector_report import games


def study():
    reference = json.loads(Path("results/span.json").read_text())
    if reference["dev"] != [DEV.start, DEV.stop - 1]:
        raise ValueError("wrong development group")
    results = {
        "calibration": {
            role: audit(map(profile, games(SIM / "cal", role, CAL))) for role in ROLES
        }
    }
    for label in ("instinct", "binary", "span"):
        folder, files = verify(label)
        before = json.loads((PRIOR / f"trace-{label}.json").read_text())
        after = json.loads((ROOT / f"binding-span-{label}.json").read_text())
        if (
            not list(map(digest, files))
            == reference["actors"][label]
            == before["actors"]
            == after["actors"]
        ):
            raise ValueError("changed policy")
        for role, row in after["roles"].items():
            if any(
                row.get(k, 0) != before["roles"][role].get(k, 0)
                for k in (
                    "wins",
                    "runs",
                    "high",
                    "recurrent",
                    "eligible",
                    "explicit",
                    "rotated",
                )
            ):
                raise ValueError("original audit did not replicate")
            row["supply"] = audit(map(profile, games(folder, role, DEV)))
            if row["supply"]["wins"] != row["wins"]:
                raise ValueError("wrong supply denominator")
        results[label] = after
    results["menus"] = {k: check(k) for k in ("fit", "other")}
    if (
        sum(x["replication"]["counts"]["menus"] for x in results["menus"].values())
        != 108
    ):
        raise ValueError("missing menus")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    text = json.dumps(study(), indent=2, allow_nan=False) + "\n"
    output = Path("results/relay-study.json")
    if a.verify:
        if text != output.read_text():
            raise ValueError("different result")
    else:
        output.write_text(text)
