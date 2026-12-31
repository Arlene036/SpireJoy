"""Reproduce wins and decompose terminal scores. The score definition stays locked."""

from pathlib import Path

if __name__ == "__main__":
    from g57_uid import install

    install()

from g26_eval import encode
from g100_wins import review
from g101_eval import read
from g101_play import ARMS, settings
from v8_collect import digest

if __name__ == "__main__":
    games = [
        review(k, r, settings)
        for k in ARMS
        for rows in read(k).values()
        for r in rows
        if r["won"]
    ]
    Path("results/graph101-wins.json").write_text(
        encode({"source": digest(Path(__file__)), "verified": games}) + "\n"
    )
