"""Replay the unchanged natural-trajectory audit on the matched A10 runs."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g111_receipts as audit
from g26_eval import encode
from g108_receipts import audit_totals
from g112_play import file, read, settings, stamp
from v8_collect import digest


def finalize(k, result):
    audit_totals(result["strikes"])
    result["dependencies"]["g112_receipts.py"] = digest(Path(__file__))
    Path(f"results/graph112-{k}-receipts.json").write_text(encode(result) + "\n")


def binding():
    return patch.multiple(
        audit, file=file, read=read, settings=settings, stamp=stamp, finalize=finalize
    )


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for k in sys.argv[2:]:
            audit.report(k, int(sys.argv[1]))
