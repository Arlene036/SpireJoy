"""Freeze the independent JoyRM 17 executable and compare it to 16 on existing runs."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import joy16_rewards
from g14_first import DEST, OUT, ROLES, N, digest, read, selected, write
from joyrm.joy17 import Joy17RewardModel

PACKAGE = Path("runs/joy17/JoyRM-17.pyz")
RESULT = Path("results/graph15-reward.json")


def files():
    data = joy16_rewards.files()
    data["joyrm/joy17.py"] = Path("joyrm/joy17.py").read_bytes()
    data["__main__.py"] = (
        data["__main__.py"]
        .replace(b"joyrm.joy16", b"joyrm.joy17")
        .replace(b"Joy16RewardModel", b"Joy17RewardModel")
    )
    return data


def package():
    PACKAGE.parent.mkdir(parents=True, exist_ok=True)
    if not PACKAGE.exists():
        t = PACKAGE.with_suffix(".partial")
        with ZipFile(t, "w") as z:
            for k, v in sorted(files().items()):
                z.writestr(ZipInfo(k), v)
        t.replace(PACKAGE)
    return check()


def check():
    data = files()
    with ZipFile(PACKAGE) as z:
        if sorted(z.namelist()) != sorted(data) or any(
            z.read(k) != v for k, v in data.items()
        ):
            raise ValueError("scorer changed")
    return digest(PACKAGE)


def isolated(games):
    with TemporaryDirectory() as d:
        out = subprocess.check_output(
            [sys.executable, "-I", "-S", PACKAGE.resolve()],
            cwd=d,
            input="".join(json.dumps(g) + "\n" for g in games),
            text=True,
        )
    return [json.loads(x) for x in out.splitlines()]


def add(c, r, high):
    if r["version"] != "JoyRM/17":
        raise ValueError("wrong evaluator")
    c.update(runs=1)
    if not r["reward"]:
        return
    q, p = r["rule17"], r["rule16"]
    c.update(
        wins=1,
        high=int(high),
        before=p["reward"],
        after=q["reward"],
        old_zero=int(p["synergy"] == 0),
        new_zero=int(q["synergy"] == 0),
        changed=int(q["reward"] != p["reward"]),
        ceiling=int(q["joy"] >= 1),
    )
    for x in r["receipts"]:
        c.update(x["counts"])
        c.update({k + "_battles": 1 for k in x["mass"]})
        c.update(
            new_receipt=int(x["damage"] > 0),
            fights=1,
            repeated=int(x["sustained"] > 0),
            later=int(x["later"] > 0),
        )


def audit():
    signature = package()
    old = joy16_rewards.PACKAGE
    judge = Joy17RewardModel()
    totals = {}
    examples = []
    paired = json.loads(
        (OUT / "forks.html").read_text().split("const rows=")[1].split(", el=id")[0]
    )
    for role, h in enumerate(ROLES):
        c = Counter()
        for idx, (_, s, _, _, _) in enumerate(selected(h), 1):
            case = role * N + idx
            ref = paired[case - 1]
            if ref["opening"] != s:
                raise ValueError("wrong opening")
            a = ref["on"]
            b = ref["off"]
            x = []
            games = []
            for k, v in enumerate(ref["options"]):
                (game,) = read(DEST / f"{h}-{s}-{k}.gz")
                game.pop("kg")
                games.append(game)
                r = judge.evaluate(game)
                if (
                    game["won"] != v["win"]
                    or abs(v["R"] - r.get("rule16", {}).get("reward", 0)) > 1e-7
                ):
                    raise ValueError("legacy reward mismatch")
                x.append(r)
                add(c, r, v["highlight"])
            if case == 34:
                # This development example is never a label or a test state.
                if isolated(games) != json.loads(json.dumps(x)):
                    raise ValueError("standalone scorer mismatch")
                for r in x:
                    examples.append(
                        {
                            "old": r["rule16"],
                            "new": r["rule17"],
                            "receipts": r["receipts"],
                        }
                    )
            if x[a]["reward"] and x[b]["reward"]:
                c.update(both_win=1)
                for label in ["rule16", "rule17"]:
                    c[label + "_on_higher"] += int(
                        x[a][label]["reward"] > x[b][label]["reward"]
                    )
        totals[h] = c
    write(
        RESULT,
        {
            "model": signature,
            "parent": digest(old),
            "development_34": examples,
            "arms": totals,
        },
    )
    print(totals)


if __name__ == "__main__":
    audit()
