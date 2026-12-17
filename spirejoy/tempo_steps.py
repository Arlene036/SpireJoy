"""Control for the number of menu updates. Freeze both PPO actors byte-for-byte."""

import argparse
import json
import shutil

from soft_fit import actor_files, check
from switch_fit import restore
from tempo_data import collect_sample
from tempo_fit import specialize, validated
from tempo_trial import FRESH_EVAL, ROOT
from v9_collect import collect, digest

FOLDER = ROOT / "short"
LABEL = "short"


def files_for(label):
    from tempo_trial import actors

    if label == LABEL:
        metadata()
        return actor_files(FOLDER)
    return actors(label)


def metadata():
    d = json.loads((FOLDER / "summary.json").read_text())
    source = validated("win")
    n = validated("tempo")["rank"]["chosen"]["step"]
    if (
        d["actors"][:2] != source["actors"][:2]
        or d["actors"] != [digest(p) for p in actor_files(FOLDER)]
        or d["rank"]["chosen"]["step"] != n
        or d["rank"]["comparisons"] != source["rank"]["comparisons"]
        or d["training"] != source["training"]
        or d["label"] != "win"
        or d["alpha"] != 0
    ):
        raise ValueError("unmatched control")
    return d


def fit():
    import torch

    torch.set_num_threads(2)
    d = validated("win")
    steps = validated("tempo")["rank"]["chosen"]["step"]
    if steps != validated("pulse")["rank"]["chosen"]["step"]:
        raise ValueError("different regularization budgets")
    _, menus, guards, info = collect_sample()
    if info != d["training"]:
        raise ValueError("different rollouts")
    model, _ = restore()
    source = ROOT / "win"
    model.load_state_dict(
        torch.load(source / "joint.pt", weights_only=True, map_location="cpu")["model"]
    )
    draft, rank = specialize(model, menus, guards, "win", steps=steps)
    if (
        rank["chosen"]["step"] != steps
        or abs(rank["initial"]["rank"] - d["rank"]["initial"]["rank"]) > 1e-6
    ):
        raise ValueError("does not reproduce the initial head or target step")
    FOLDER.mkdir(parents=True, exist_ok=True)
    for src in actor_files(source)[:2]:
        shutil.copyfile(src, FOLDER / src.name)
    draft.export(actor_files(FOLDER)[2], False, "tempo-win-short-draft")
    d.update(
        rank=rank, actors=[digest(p) for p in actor_files(FOLDER)], rank_step_cap=steps
    )
    (FOLDER / "summary.json").write_text(json.dumps(d, indent=2, allow_nan=False))
    return metadata()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    d = metadata() if (FOLDER / "summary.json").is_file() else fit()
    print(d["rank"]["chosen"], flush=True)
    files = actor_files(FOLDER)
    path = ROOT / ("eval-" + LABEL)
    collect(path, files[:2], FRESH_EVAL, "eval", args.jobs, draft=files[2])
    check(path, files, FRESH_EVAL, "eval")
