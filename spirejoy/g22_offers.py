"""Which graph interventions can change a rank on the actual full-run states?"""

import json
from pathlib import Path
from unittest.mock import patch

import g21_offer_gap as audit
from g21_collect import write
from g22_eval import DEST, check
from g22_run import FOLDER, ROLES, TEST, relation


def main():
    ref = json.loads(DEST.read_text())
    if ref["locks"] != check() or ref["subset_only"]:
        raise ValueError("not evaluated")
    weight = relation("guide")["lambda"]
    out = {"lambda": weight, "lock": ref["locks"]["guide"], "runs_per_role": len(TEST)}
    with patch.object(audit, "FOLDER", FOLDER):
        for h in ROLES:
            results = out[h] = audit.audit(h, TEST, weight)
            for name, v in ref["cells"]["guide"][h]["picks"].items():
                if v != [results[name]["selected"], results[name]["menus"]]:
                    raise ValueError("unmatched exposure")
    write(Path("results/graph22-offers.json"), out)


if __name__ == "__main__":
    main()
