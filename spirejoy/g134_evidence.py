"""Reconcile natural runs, legal opportunities and independent combat receipts."""

import json
import sys
import zlib
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g131_events as audit
import g133_engine as engine
import g133_late as late
import g133_opportunity as offers
import g134_play as play
from g26_eval import HEROES, encode
from v8_collect import digest

original = audit.origin
measure0 = audit.measure
KEYS = ("guard", *play.NEW)


def scripts():
    return {
        f: digest(Path(f))
        for f in (
            "g134_evidence.py",
            "g134_play.py",
            "g131_events.py",
            "g133_engine.py",
            "g133_late.py",
            "g129_startup.py",
            "g133_opportunity.py",
            "g124_opportunity.py",
            "g125_opportunity.py",
        )
    }


def origin(k):
    result = original(k)
    result["inputs"].update(scripts())
    return result


def measure(job):
    h, s, c = measure0(job)
    p = play.path(job[0], h, s)
    g = json.loads(zlib.decompress(p.read_bytes()))
    battles = g["bosses"]
    # Keys in serialized JSON are lexicographic, so do not take the last item.
    for i in range(len(battles)):
        b = battles[str(i)]
        if not b["cleared"]:
            c["failed_act" + str(b["act"]) + "_" + b["room"]] += 1
            if i + 1 != len(battles):
                raise ValueError("unexpected recovery")
    if any(b["act"] == 3 for b in battles.values()):
        a = late.analyze({"complete_j": job[4], "opening": s, "won": job[5]}, battles)
        c["late_entries"] += 1
        for k in ("impossible_after_2", "act1", "act2", "act3", "any_last_boss_high"):
            c["late_" + k] += a[k]
    return [h, s, c]


def save(tag, x):
    Path(f"results/graph134-{tag}.json").write_text(encode(x) + "\n")


def report():
    data = audit.base.prev.report()
    save("events", data)
    opportunities = {"code": scripts()}
    evidence = {"source": scripts()}
    for k in play.NORMAL:
        if k in KEYS:
            x = json.loads((play.BASE / f"{k}-opportunity.json").read_text())
            if x["records"] != digest(play.file(k)):
                raise ValueError("unmatched choices")
            opportunities[k] = x
        y = engine.inspect(k)
        if k in KEYS:
            item = opportunities[k]["data"][engine.CARD]
            if y["acquired"] != item.get("picked", 0) or y["used"] != item.get(
                "played", 0
            ):
                raise ValueError("usage mismatch")
        evidence[k] = y
        for h in HEROES:
            c = Counter(data["heroes"][h]["totals"][k])
            print(
                k,
                h,
                c["late_entries"],
                c["late_impossible_after_2"],
                c["all_theme_two_wins"],
            )
    save("opportunity", opportunities)
    save("engine", evidence)


def setup():
    patch.multiple(audit, play=play, origin=origin, measure=measure).start()
    audit.install_scope()
    patch.object(engine, "play", play).start()
    patch.multiple(offers, KEYS=KEYS, play=play).start()
    offers.scope().start()


if __name__ in ("__main__", "__mp_main__"):
    setup()
    if __name__ == "__main__":
        n = int(sys.argv[1])
        for key in sys.argv[2:] or [*play.ARMS, "report"]:
            if key == "report":
                report()
            elif key in play.ARMS:
                audit.base.prev.instrument.one(key, n)
                if key in KEYS:
                    offers.collect(key, n)
            else:
                raise ValueError(key)
