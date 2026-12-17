"""Expand two diagnostic panels without reusing their outcomes for the fit.

Ranks use the sampled policy heads so the predictions can be audited before
finishing this fit. Separately compare those heads against the full-coverage
versions on identical public menus. Short probes have no terminal target.
"""

import argparse
import json

from loom_cache import SHARDS
from loom_exposure import report
from loom_rank import run
from prism_collect import TRAIN
from span_data import ROOT
from stride_data import FIT


def remaining():
    n = len(TRAIN)
    extra = tuple((a, min(a + 6, n)) for a in range(SHARDS[-1][1], n, 6))
    if [i for a, b in (*SHARDS, *extra) for i in range(a, b)] != list(range(n)):
        raise ValueError("invalid continuation split")
    return extra


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("kind", choices=("ranks", "exposure"))
    a = cli.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = ROOT / (a.kind + ".json")
    if a.kind == "ranks":
        run(remaining(), dest)
    else:
        dest.write_text(json.dumps(report(len(FIT)), indent=2, allow_nan=False) + "\n")
