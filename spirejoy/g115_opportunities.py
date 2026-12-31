"""Apply the frozen card-specific diagnostics only after natural evaluation."""

from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import g112_opportunities as audit
from g26_eval import encode
from g115_play import CELLS, file, read, settings
from v8_collect import digest


def report():
    with patch.multiple(audit, CELLS=CELLS, file=file, read=read, settings=settings):
        return dict(audit.report(), wrapper=digest(Path(__file__)))


if __name__ == "__main__":
    Path("results/graph115-opportunities.json").write_text(encode(report()) + "\n")
