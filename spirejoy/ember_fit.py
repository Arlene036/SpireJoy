"""Controlled joint update with an external terminal evaluator and matching fork payments."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import ember_rewards
import tandem_fit
from chord_fit import valid_step
from chord_loss import adjust, fork_loss
from ember_rewards import ROOT
from loom_fit import RATE, STEPS, objective
from relay_cache import model_for
from soft_fit import actor_files
from tandem_fit import prepare
from v9_collect import digest

FOLDER = ROOT / "ember"


def config():
    return {
        "reference": digest(tandem_fit.ROOT / "binary/summary.json"),
        "trainer": digest(Path(__file__)),
        "relabel": digest(Path("rise_fit.py")),
        "payments": digest(ember_rewards.TABLE),
        "model": digest(ember_rewards.PACKAGE),
        "parent": tandem_fit.config("binary"),
    }


def validate():
    ref = tandem_fit.validate("binary")
    d = json.loads((FOLDER / "summary.json").read_text())
    if not (
        d["config"] == config()
        and d["training"] == ref["training"]
        and d["actors"] == list(map(digest, actor_files(FOLDER)))
        and d["checkpoint"] == digest(FOLDER / "joint.pt")
        and len(d["path"]) == STEPS + 2
        and d["menu_errors"] == ref["menu_errors"]
        and all(valid_step(v) and 0 < v["comparison"] < 100 for v in d["path"])
        and all(v > 0 for v in d["delta"].values())
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["path"][-1]["draft"][1]) < 1e-5
    ):
        raise ValueError("unverified actor")
    return d


def train():
    import torch

    from loom_batches import check
    from loom_net import groups

    torch.set_num_threads(3)
    if (FOLDER / "summary.json").exists():
        validate()
        return
    ref = tandem_fit.validate("binary")
    stamp = config()
    with TemporaryDirectory(dir=ROOT) as folder:
        rows, info, pairs = prepare(Path(folder), ember_rewards.load())
        net = model_for("binary")
        errors = check(net, [pairs[0]])
        if info != ref["training"] or errors != ref["menu_errors"]:
            raise ValueError("training comparison needs identical input tensors")
        params = groups(net)
        before = {k: [w.detach().clone() for w in v] for k, v in params.items()}
        opt = torch.optim.Adam(
            [{"params": v, "lr": RATE[k]} for k, v in params.items()]
        )
        path = []
        for step in range(STEPS + 1):
            training = step < STEPS
            opt.zero_grad(set_to_none=True)
            out = objective(net, rows, 1, training)
            if not valid_step(out):
                raise ValueError("outside KL budget")
            out["comparison"] = fork_loss(net, pairs, 1, training)
            path.append(out)
            print(step, out, flush=True)
            if training:
                opt.step()
        solution = adjust(net, rows, pairs, 1)
        post = objective(net, rows, 1, False)
        post["comparison"] = fork_loss(net, pairs, 1, False)
        if not valid_step(post) or stamp != config():
            raise ValueError("unsafe or stale fit")
        path.append(post)
        movement = {
            k: max(
                (w - t).detach().abs().max().item()
                for w, t in zip(v, before[k], strict=True)
            )
            for k, v in params.items()
        }
        FOLDER.mkdir(exist_ok=True)
        for i, p in enumerate(actor_files(FOLDER)):
            net.export(p, i == 1, "ember", draft=i == 2)
        torch.save({"model": net.state_dict()}, FOLDER / "joint.pt")
        summary = {
            "config": stamp,
            "actors": list(map(digest, actor_files(FOLDER))),
            "training": info,
            "menu_errors": errors,
            "path": path,
            "solve": solution,
            "delta": movement,
            "checkpoint": digest(FOLDER / "joint.pt"),
        }
        (FOLDER / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        validate()
        print("saved", movement, flush=True)


if __name__ == "__main__":
    train()
