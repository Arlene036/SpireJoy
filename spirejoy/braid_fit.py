"""Controlled tower fit with before/after audit of the constrained draft projection."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import braid_rewards
import tandem_fit
from braid_forks import ROOT
from canopy_trial import DEV
from chord_fit import valid_step
from chord_loss import adjust, fork_loss
from junction_data import write
from loom_fit import RATE, STEPS, objective
from relay_cache import model_for
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest
from wake_observe import BINARY

FOLDER = ROOT / "braid"
EVAL = ROOT / "eval-braid"


def config():
    return {
        "reference": digest(tandem_fit.ROOT / "binary/summary.json"),
        "trainer": digest(Path(__file__)),
        "relabel": digest(Path("rise_fit.py")),
        "payments": digest(braid_rewards.TABLE),
        "model": digest(braid_rewards.PACKAGE),
        "parent": tandem_fit.config("binary"),
    }


def validate():
    ref = tandem_fit.validate("binary")
    d = json.loads((FOLDER / "summary.json").read_text())
    if not (
        d["config"] == config()
        and d["training"] == ref["training"]
        and d["menu_errors"] == ref["menu_errors"]
        and len(d["path"]) == STEPS + 2
        and d["actors"] == list(map(digest, actor_files(FOLDER)))
        and d["checkpoint"] == digest(FOLDER / "joint.pt")
        and all(valid_step(v) and 0 < v["comparison"] < 100 for v in d["path"])
        and all(v > 0 for v in d["delta"].values())
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["path"][-1]["draft"][1]) < 1e-5
    ):
        raise ValueError("unverified update or unmatched control")
    return d


def train():
    import torch

    from loom_batches import check
    from loom_net import forward, groups

    torch.set_num_threads(3)
    if (FOLDER / "summary.json").exists():
        return validate()
    stamp = config()
    with TemporaryDirectory(dir=ROOT) as folder:
        rows, info, pairs = tandem_fit.prepare(Path(folder), braid_rewards.load())
        net = model_for("binary")
        errors = check(net, [pairs[0]])
        ref = tandem_fit.validate("binary")
        if info != ref["training"] or errors != ref["menu_errors"]:
            raise ValueError("training tensors differ")
        params = groups(net)
        initial = {k: [w.detach().clone() for w in v] for k, v in params.items()}
        opt = torch.optim.Adam(
            [{"params": v, "lr": RATE[k]} for k, v in params.items()]
        )
        history = []
        menu = []
        for step in range(STEPS + 2):
            training = step < STEPS
            if step == STEPS + 1:
                before = net.draft_out.weight.detach().clone()
                solution = adjust(net, rows, pairs, 1)
            opt.zero_grad(set_to_none=True)
            out = objective(net, rows, 1, training)
            out["comparison"] = fork_loss(net, pairs, 1, training)
            if not valid_step(out):
                raise ValueError("outside trust region")
            with torch.no_grad():
                menu.append(forward(net, pairs[0])[0].tolist())
            history.append(out)
            print(step, out, flush=True)
            if training:
                opt.step()
        if stamp != config():
            raise ValueError("changed training data")
        delta = {
            k: max(
                (w - t).detach().abs().max().item()
                for w, t in zip(v, initial[k], strict=True)
            )
            for k, v in params.items()
        }
        FOLDER.mkdir(exist_ok=True)
        for i, p in enumerate(actor_files(FOLDER)):
            net.export(p, i == 1, "braid", draft=i == 2)
        torch.save(
            {"model": net.state_dict(), "pre_adjust": before, "menu_logits": menu},
            FOLDER / "joint.pt",
        )
        write(
            FOLDER / "summary.json",
            {
                "config": stamp,
                "actors": list(map(digest, actor_files(FOLDER))),
                "training": info,
                "menu_errors": errors,
                "path": history,
                "solve": solution,
                "delta": delta,
                "checkpoint": digest(FOLDER / "joint.pt"),
            },
        )
        print("saved", delta, flush=True)
        return validate()


def check_eval():
    config = json.loads((EVAL / "config.json").read_text())
    if config != ["trace-eval", digest(BINARY), *validate()["actors"], list(DEV)] or {
        p.stem for p in EVAL.glob("*.gz")
    } != {f"{h}-{s}" for h in ROLES for s in DEV}:
        raise ValueError("incomplete development panel")
    return EVAL


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--evaluate", action="store_true")
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    train()
    if args.evaluate:
        policy = actor_files(FOLDER)
        collect(
            EVAL,
            policy[:2],
            DEV,
            "trace-eval",
            args.jobs,
            actor=BINARY,
            draft=policy[2],
        )
        print("verified", check_eval())
