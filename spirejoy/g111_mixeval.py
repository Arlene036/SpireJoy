"""Post hoc third arm, using identical evaluation states and score definition."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
from g26_eval import HEROES, encode
from g65_panel import paired
from g66_picks import counts
from g111_eval import read as reference
from g111_play import ARMS as primary
from g111_rescue import KEY, OUT, ROOT, TEST, check, settings, stamp
from v8_collect import digest

ARMS = {KEY: primary["full"]}


def binding():
    return patch.multiple(
        runner, BASE=ROOT, ARMS=ARMS, TEST=TEST, settings=settings, stamp=stamp
    )


def checkpoint():
    with binding():
        return {KEY: (*settings(KEY, "Silent", TEST[0], False), runner.read(KEY))}


def audit():
    import torch

    import g94_audit as probe
    import g103_audit as sample
    from g76_train import read_net
    from g89_audit import panel
    from g98_audit import repaired
    from g110_train import PARENT

    def actor(k, step=None):
        if step not in (None, 152, 176):
            raise ValueError(k)
        return read_net(PARENT if step == 152 else ROOT / "full/step176")

    with (
        torch.no_grad(),
        patch.object(probe, "actor", actor),
        patch.multiple(
            sample,
            actor=actor,
            ARMS=ARMS,
            settings=settings,
            stamp=stamp,
            COLD={},
            SWAPS={},
            corrected=lambda k: True,
        ),
    ):
        out = {"sampling": sample.validate(KEY)}
        for h in HEROES:
            rows = [(m, repaired(r)) for m, r in panel(h)]
            out[h] = probe.tracking(rows, KEY, steps=(152, 176))
    return out


def report():
    import torch

    from effect_rules import load_vocab
    from g75_report import use
    from g91_report import COMMUNITY, describe
    from g98_report import extra
    from g100_wins import review

    torch.set_num_threads(1)
    training = check()
    if digest(Path(settings(KEY, "Silent", 0)[1]["SPIRE_RELATION"])) != digest(
        ROOT / "full/step176/edges.json"
    ):
        raise ValueError("graph coefficients changed")
    if json.loads((ROOT / "verified.json").read_text()) != training:
        raise ValueError("training records changed")
    a = checkpoint()[KEY][2]
    lex = load_vocab()
    cards = json.loads(COMMUNITY.read_text())["community"]
    answer = {
        "code": digest(Path(__file__)),
        "data": digest(ROOT / (KEY + ".jsonl")),
        "training": training,
        "audit": audit(),
        "verified": [],
    }
    comparisons = {k: reference(k) for k in ("full", "local")}
    for h in HEROES:
        rows = a[h]
        x = [extra(r) for r in rows]
        for v in rows:
            if v["won"]:
                answer["verified"].append(review(KEY, v, settings))
        keys = list(cards[h])
        answer[h] = {
            "metrics": describe(rows, x),
            "usage": use(rows),
            "order": keys + ["skip"],
            "rates": counts(rows, keys, lex).sum(0).astype(int).tolist(),
            "paired": {},
        }
        for other, records in comparisons.items():
            if [r["opening"] for r in rows] != [v["opening"] for v in records[h]]:
                raise ValueError("unpaired assessment")
            y = [extra(v) for v in records[h]]
            answer[h]["paired"][other] = {
                t: paired([u[t] - v[t] for u, v in zip(x, y, strict=True)])
                for t in ("act1", "act2", "complete_j", "won", "joy_win")
            }
    return answer


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    if sys.argv[1] == "report":
        OUT.write_text(encode(report()) + "\n")
    else:
        with binding():
            runner.play(KEY, int(sys.argv[1]))
