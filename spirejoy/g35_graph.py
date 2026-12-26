"""Post-training inference-only graph interventions at the frozen parent."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g34_eval import measurements
from g35_design import OUT, PRE, TEST
from g35_eval import METRICS, STREAM, collect, read, timing
from g35_report import cell, load_vocab
from v8_collect import digest


def overlay(path, scale):
    if scale not in (0, 4):
        raise ValueError("not an intervention")
    for name in ("combat.e2ew", "build.e2ew"):
        copyfile(PRE / name, path / name)
    if scale == 0:
        copyfile(PRE / "off.json", path / "edges.json")
    else:
        x = json.loads((PRE / "edges.json").read_text())
        x["coefficients"] = [v * scale for v in x["coefficients"]]
        (path / "edges.json").write_text(encode(x))
    assert all(identity(path)[k] == identity(PRE)[k] for k in ("combat", "build"))


def play(item):
    policy, h, start = item
    r, g = collect(policy, h, start, STREAM)
    if r["cap"]:
        raise ValueError("capped test")
    return dict(measurements(h, r, g), **timing(g))


def selected(x):
    return [(act, floor, options[pick]) for act, floor, options, pick, _ in x["picks"]]


def report(workers):
    vocab = load_vocab()
    base = read("pre")
    output = {"parent": identity(PRE), "source": digest(Path(__file__)), "arms": {}}
    for scale in (0, 4):
        with TemporaryDirectory(dir=OUT) as root:
            path = Path(root)
            overlay(path, scale)
            result = {"model": identity(path)}
            with ThreadPoolExecutor(workers) as pool:
                for h in HEROES:
                    rows = list(pool.map(play, [(path, h, start) for start in TEST]))
                    ref = base[h]
                    data = cell(rows, vocab)
                    data["different"] = sum(
                        selected(a) != selected(b)
                        for a, b in zip(rows, ref, strict=True)
                    )
                    data["delta"] = contrast(rows, ref, METRICS)
                    result[h] = data
                    print(
                        scale,
                        h,
                        data["different"],
                        data["act1"],
                        data["act2"],
                        data["wins"],
                        round(data["means"]["complete_j"], 4),
                        flush=True,
                    )
            output["arms"][str(scale)] = result
    Path("results/graph35-graph.json").write_text(encode(output) + "\n")


if __name__ == "__main__":
    report(int(sys.argv[1]))
