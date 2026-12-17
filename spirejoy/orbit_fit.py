"""Increase the number of training openings, keep PPO steps and sample size fixed."""

import argparse
import json
from collections import Counter

import accord_fit
import compass_fit
import reprise_fit
from compass_data import extension
from orbit_trial import ROOT, validate_split
from reprise_expand import OPENINGS, PILOT, schedule, verify
from reprise_reward import Reprise
from soft_fit import check
from tempo_data import collect_sample
from tempo_trial import actors
from v9_collect import ACTOR, ROLES, digest, read

ARMS = {"orbit_win": ("win", 1.0), "orbit": ("reprise", 1.0)}


def manifest():
    return {
        **reprise_fit.manifest(),
        "pilot": {
            key: digest(PILOT / key)
            for key in (
                "new/config.json",
                "extra/config.json",
                "extra/roots.json",
                "coverage.json",
            )
        },
    }


def validated(label="orbit"):
    result = compass_fit.validated(label, root=ROOT, arms=ARMS, config=manifest)
    prior = reprise_fit.validated()
    if (
        result["training"]["draws"] != prior["training"]["draws"]
        or result["training"]["menus"] <= prior["training"]["menus"]
    ):
        raise ValueError("unexpected sample size or coverage")
    return result


def expanded():
    validate_split()
    files = actors("collect")
    check(PILOT / "new", files, OPENINGS, "sweep")
    verify(PILOT / "new")
    roots, report = schedule()
    second = PILOT / "extra"
    if (
        report != json.loads((PILOT / "coverage.json").read_text())
        or roots != json.loads((second / "roots.json").read_text())
        or set(roots) != {p.stem for p in second.glob("*.gz")}
        or json.loads((second / "config.json").read_text())
        != ["sweep", digest(ACTOR), *map(digest, files), list(OPENINGS)]
    ):
        raise ValueError("changed expansion or missing continuations")
    verify(second, roots)
    batches = [
        ("new", k, s, PILOT / "new" / f"{k}-{s}.gz") for s in OPENINGS for k in ROLES
    ]
    extra = extension()
    for key, idx in sorted(roots.items()):
        k, token = key.split("-")
        extra.append((k, int(token), idx, second / (key + ".gz")))
    batches.extend(("extension", k, s, p) for k, s, _, p in extra)
    return batches, {(k, s, i) for k, s, i, _ in extra}


def dataset(*, scorer, observe_menu):
    batches, exclude = expanded()
    sample, menus, guards, info = collect_sample(
        additional=batches, exclude=exclude, scorer=scorer, observe_menu=observe_menu
    )
    fresh = Counter()
    for _, _, s, p in batches:
        if s in OPENINGS:
            _, *branches = read(p)
            fresh.update(menus=int(bool(branches)), options=len(branches))
    if (
        info["sources"]["natural"]["games"] != 128
        or len(menus) != 187 + fresh["menus"]
        or info["options"] != 753 + fresh["options"]
        or info["draws"] != 7680
        or len(exclude) != 64
    ):
        raise ValueError("incomplete expansion")
    info["added"] = dict(fresh)
    info["depth"] = json.loads((PILOT / "coverage.json").read_text())
    return sample, menus, guards, info


def training():
    return accord_fit.paired_data(Reprise, build=dataset)


def fit(labels):
    import torch

    torch.set_num_threads(2)
    sample, keys, menus, pooled, guards, info = training()
    print("training", json.dumps(info), flush=True)
    for label in labels:
        compass_fit.fit(
            (sample, pooled, guards, info),
            ARMS[label][0],
            root=ROOT,
            arms=ARMS,
            config=manifest,
            project="orbit",
        )
        if validated(label)["training"] != info:
            raise ValueError("changed training positions")
    if set(labels) == set(ARMS):
        from orbit_evidence import record

        record(keys, menus, pooled, guards, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    fit(p.parse_args().labels)
