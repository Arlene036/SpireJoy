"""After fitting, audit witnessed paths from card-funded plays to damage and absorbed block."""

import json
import zlib
from collections import Counter
from pathlib import Path

import g145_play as play
from g26_eval import encode
from g144_energy import audit
from v8_collect import digest


def main():
    src = {
        k: digest(Path(k))
        for k in (
            "g145_energy.py",
            "g144_energy.py",
            "joyrm/realized.py",
            "joyrm/settled30.py",
            "v9_score.py",
            "g145_play.py",
        )
    }
    data = {}
    for k in play.NEW:
        src[str(play.file(k))] = digest(play.file(k))
        for h, rows in play.read(k).items():
            c = Counter()
            for x in rows:
                p = play.path(k, h, x["opening"])
                if digest(p) != x["event_hash"]:
                    raise ValueError("event drift")
                for b in json.loads(zlib.decompress(p.read_bytes()))["bosses"].values():
                    if b["room"] == "boss":
                        c.update(audit(b))
            if (
                c["realized"] != c["direct"] + c["missed"]
                or c["spend"] != c["realized"] + c["no_receipt"]
            ):
                raise ValueError("coverage")
            data[h + "/" + k] = c
            print(h, k, c, flush=True)
    Path("results/graph145-energy.json").write_text(
        encode({"source": src, "groups": data}) + "\n"
    )


if __name__ == "__main__":
    main()
