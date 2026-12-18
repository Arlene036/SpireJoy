"""Attach stable zone snapshots and event counts to a private evaluation-only runner."""

import argparse
import json
import subprocess

from canopy_trial import DEV
from cohort_fit import check_eval
from horizon_collect import WORK
from mesh_eval import actors
from mesh_rewards import ROOT
from v9_collect import ROLES, collect, digest, read

OBSERVER = WORK / "target/release/examples/mesh_observer"
PIN = "cc8b9cb66fc2b650aa0bd7ba0ac9d41da56fd5444b61c734cb7fe7d71928995d"
SOURCE = WORK / "examples/wake.rs"

# Sort instance ids within each zone. No pile order, no new policy features.
DECISION = """
        if let Some(i)=self.current {
            let b=self.fights.get_mut(&i).unwrap();
            let s=env.rm().combat.as_ref().unwrap();
            let p=&s.player;
            let zones=[&p.hand[..],&p.draw[..],&p.discard[..],&p.play[..],&p.exhaust[..]].map(|z|{
                let mut ids:Vec<_>=z.iter().map(|u|u.get()).collect();
                ids.sort_unstable();
                ids
            });
            let idx=b["events"].as_array().unwrap().len();
            let master=s.deck_link.map(|l| [l.first_uid,l.len]);
            if b.get("zones").is_none() {
                b["original"]=json!(master);
                b["zones"]=json!([]);
            }
            b["zones"].as_array_mut().unwrap().push(json!([idx,s.round,zones]));
        }
"""
COUNTS = """
            [s.player.hand.len(),s.player.draw.len(),s.player.discard.len(),
             s.player.play.len(),s.player.exhaust.len()],
"""
STORE = """
                let buckets=e.as_array_mut().unwrap().pop().unwrap();
                let b=self.fights.get_mut(&i).unwrap();
                if b.get("buckets").is_none() { b["buckets"]=json!([]); }
                b["buckets"].as_array_mut().unwrap().push(buckets);
"""


def build():
    if digest(SOURCE) != PIN:
        raise ValueError("requires the pinned Wake observer")
    code = SOURCE.read_text()
    for k, t in [
        ("            detail,\n", "            detail,\n" + COUNTS),
        (
            "                let dest = self.fights",
            STORE + "                let dest = self.fights",
        ),
        ("        step\n    }\n}", DECISION + "        step\n    }\n}"),
    ]:
        if code.count(k) != 1:
            raise ValueError("unsupported event layout")
        code = code.replace(k, t)
    out = WORK / "examples/mesh_observer.rs"
    out.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", out], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--release",
            "--locked",
            "--example",
            "mesh_observer",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
    print("observer", digest(OBSERVER), flush=True)


def strip(g):
    return {
        **g,
        "bosses": {
            k: {
                field: v
                for field, v in b.items()
                if field not in ("zones", "buckets", "original")
            }
            for k, b in g["bosses"].items()
        },
    }


def check(label):
    folder = ROOT / ("pool-" + label)
    if json.loads((folder / "config.json").read_text()) != [
        "trace-eval",
        *map(digest, [OBSERVER, *actors(label)]),
        list(DEV),
    ] or {p.stem for p in folder.glob("*.gz")} != {
        f"{h}-{s}" for h in ROLES for s in DEV
    }:
        raise ValueError("incomplete zone panel")
    if label == "binary":
        parent = check_eval("binary")
        for f in folder.glob("*.gz"):
            if strip(read(f)[0]) != read(parent / f.name)[0]:
                raise ValueError("observer changed control")
    return folder


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["build", "binary", "mesh"])
    cli.add_argument("--jobs", type=int, default=5)
    a = cli.parse_args()
    if a.mode == "build":
        build()
    else:
        files = actors(a.mode)
        collect(
            ROOT / ("pool-" + a.mode),
            files[:2],
            DEV,
            "trace-eval",
            a.jobs,
            actor=OBSERVER,
            draft=files[-1],
        )
        print("verified", check(a.mode))
