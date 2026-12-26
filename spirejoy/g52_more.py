"""Additional same-seed controls. Do not mutate the registered trial or the game client."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g34_eval import measurements
from g35_eval import timing
from g36_events import audit
from g44_proof import audit as proof
from g48_play import counts
from g51_clean import model, policy
from g52_eval import file, jobs, records
from g52_play import BASE, check, lock, setup
from joyrm.finish39 import adjust
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate
from v8_collect import digest

# Reuse exactly the same pre51 auxiliary actor unless isolating navigation.
EXTRA = {
    "equal52": ("split52", False, False, False),
    "heavy52": ("split52", False, False, True),
    "route52": ("search52", False, True, False),
    "tuned52": ("split52", True, False, False),
    "tunedoff52": ("off52", True, False, False),
    "tunedplan52": ("search52", True, False, False),
}


def boost():
    spec = json.loads((BASE / "split/edges.json").read_text())
    spec["coefficients"] = [4 * x for x in spec["coefficients"]]
    spec["context39"] = [[4 * x for x in row] for row in spec["context39"]]
    return encode(spec)


def header(key):
    origin, tune, nav, strong = EXTRA[key]
    out = {"key": key, "base": lock(origin), "code": digest(Path(__file__))}
    if key == "equal52":
        p = BASE / "equal"
        source = json.loads((p / "training.json").read_text())["source"]
        if source["equal_action"] != digest(Path("g52_neutral.py")):
            raise ValueError("changed control source")
        out["equal"] = check(p)
    if tune:
        p = BASE / "tuned"
        t = json.loads((p / "training.json").read_text())
        if t["source"]["source"] != lock("split52") or len(t["history"]) != 64:
            raise ValueError("changed initialization")
        out.update(
            tuned=check(p),
            ppo=digest(Path("g52_ppo.py")),
            optimizer=digest(Path("g27_train.py")),
        )
    if nav:
        model("ref51")
        out["route"] = digest(policy("ref51")[0] / "build.e2ew")
    if strong:
        p = BASE / "boost.json"
        if p.read_text() != boost():
            raise ValueError("wrong gain")
        out["boost"] = digest(p)
    return out


def command(key, h, s):
    origin, tune, nav, strong = EXTRA[key]
    cmd, env = setup(origin, h, s)
    if tune or key == "equal52":
        p = BASE / ("tuned" if tune else "equal")
        cmd[2] = p / "combat.e2ew"
        cmd[-1] = p / "build.e2ew"
        env["SPIRE_RELATION"] = str(p / Path(env["SPIRE_RELATION"]).name)
    if nav:
        cmd[1] = policy("ref51")[0] / "build.e2ew"
    if strong:
        env["SPIRE_RELATION"] = str(BASE / "boost.json")
    return cmd, env


def replay(job):
    key, h, s = job
    cmd, env = command(key, h, s)
    p = subprocess.run(cmd, env=env, capture_output=True, timeout=180, check=True)
    g = json.loads(p.stdout)
    logs = list(map(json.loads, p.stderr.splitlines()))
    steps = [x[0] for x in logs if isinstance(x, list) and len(x) == 4]
    choices = [x for x in logs if isinstance(x, list) and len(x) != 4]
    if (
        steps != list(range(g["end"]))
        or g["retry"]
        or g["practice"]
        or (g["probes51"] and not env.get("SPIRE_BLIND51"))
        or "cap" in g
    ):
        raise ValueError(("invalid continuation", key, h, s, g.get("cap")))
    r = dict(
        brief(g),
        hero=h,
        opening=s,
        floor=g["floor"],
        cap=0,
        steps=g["end"],
        stream=int(env["SPIRE_STREAM"]),
    )
    v = measurements(h, r, g)
    v.update(timing(g))
    v.update(audit(g))
    v["resource48"] = counts([x for x in logs if isinstance(x, dict)])
    for k in ("elite", "boss"):
        v["met_" + k] = int(
            any(b["act"] == 1 and b["room"] == k for b in g["bosses"].values())
        )
    v["guarded"] = adjust(g, evaluate(g, full=True))["joy"]
    v["flags"], v["cards43"], v["choices44"] = proof(g, h, v, choices)
    return v


def read(key):
    rows = records(key, file(key), header(key))
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def play(key, n):
    if key == "heavy52":
        (BASE / "boost.json").write_text(boost())
    if file(key).exists():
        read(key)
        return
    tmp = file(key).with_suffix(".partial")
    with ProcessPoolExecutor(n) as pool, tmp.open("w") as f:
        print(encode(header(key)), file=f)
        for i, v in enumerate(pool.map(replay, jobs(key)), 1):
            print(encode(v), file=f)
            if i % 500 == 0:
                print(key, i, flush=True)
    records(key, tmp, header(key))
    tmp.replace(file(key))


if __name__ == "__main__":
    for key in sys.argv[2:]:
        play(key, int(sys.argv[1]))
