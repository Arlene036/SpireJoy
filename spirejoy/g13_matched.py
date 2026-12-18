"""Binary 128 control. Attach one extra arm only inside a standalone experiment."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import g13_fit
from g9_collect import ROLES, ROOT, digest, write
from g13_run import ARMS, OUT, TEST, config, lock, play, protocol

KEY = "awin"
NAME = "awin13"
PLAN = OUT / "matched.json"


def manifest():
    if json.loads((OUT / "protocol.json").read_text()) != protocol():
        raise ValueError("main panel changed")
    return {
        "code": digest(Path(__file__)),
        "parent": digest(OUT / "protocol.json"),
        "arm": NAME,
        "control": "amp",
        "gain": 128.0,
        "payment": "W",
    }


@contextmanager
def matched():
    # Adjust the common gain for this isolated process. Old weights stay immutable.
    old = g13_fit.GAIN
    if KEY in ARMS or KEY in g13_fit.CONFIG:
        raise ValueError("occupied label")
    try:
        ARMS[KEY] = NAME
        g13_fit.CONFIG[KEY] = (False, True)
        g13_fit.GAIN = 2 * old
        yield
    finally:
        del ARMS[KEY], g13_fit.CONFIG[KEY]
        g13_fit.GAIN = old


def verify_matched():
    plan = manifest()
    if json.loads(PLAN.read_text()) != plan:
        raise ValueError("stale secondary control")
    ref = json.loads((ROOT / ARMS["amp"] / "summary.json").read_text())
    data = json.loads((ROOT / NAME / "summary.json").read_text())
    with matched():
        if (
            any(
                data[f] != ref[f]
                for f in (
                    "start",
                    "sample",
                    "sources",
                    "data",
                    "blind",
                    "local",
                    "gain",
                    "coefficient",
                    "adaptive",
                )
            )
            or data["payment"] != "W"
            or config(KEY)["gain"] != plan["gain"]
            or data["history"][0]["usage"] != ref["history"][0]["usage"]
            or data["history"][0]["max_log_error"] > 0.003
            or len(data["history"]) != len(ref["history"])
        ):
            raise ValueError("invalid matched comparison")
    return data


if __name__ == "__main__":
    if sys.argv[1] == "train":
        write(PLAN, manifest())
        with matched():
            g13_fit.main([KEY])
    elif sys.argv[1] == "run":
        verify_matched()
        with matched():
            lock(KEY)
            with ThreadPoolExecutor(int(sys.argv[2])) as pool:
                list(pool.map(play, [(KEY, h, s) for s in TEST for h in ROLES]))
            lock(KEY)
    else:
        raise SystemExit("train | run JOBS")
