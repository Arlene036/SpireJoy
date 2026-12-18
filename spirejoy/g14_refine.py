"""Smaller trust-region trials after the 8x update was fully rejected at 1/16."""

import json
from pathlib import Path

import g14_fit
from g4_fit import safe
from g14_dose import DOSES, OUT, check_training, digest, manifest, registered, write

REPORT = Path("results/graph14-step.json")


def update(ledger, opt, params, scale, evaluate):
    import torch

    trials = []
    with torch.no_grad():
        before = [p.clone() for p in params]
        opt.step()
        after = [p.clone() for p in params]
        # Preserve the same KL limits. Measure the former minimum on step one.
        maximum = 4 if not ledger else 3
        for fraction in (*[2.0**-j for j in range(maximum, 13)], 0.0):
            for p, a, b in zip(params, before, after, strict=True):
                p.copy_(a.lerp(b, fraction))
            metrics = evaluate(scale + fraction)
            trials.append(
                {"fraction": fraction, "kl": [x[1] for x in metrics["values"]]}
            )
            if safe(metrics):
                ledger.append(trials)
                print(len(ledger), trials, flush=True)
                return scale + fraction, fraction
    raise ValueError("could not restore previous weights")


def plan():
    return {"experiment": manifest(), "line_search": digest(Path(__file__))}


def verify():
    train = check_training()
    report = json.loads(REPORT.read_text())
    if report["plan"] != plan():
        raise ValueError("modified trial")
    for k, t in train.items():
        if [attempts[-1]["fraction"] for attempts in report["steps"][k]] != [
            s["fraction"] for s in t["history"][1:]
        ]:
            raise ValueError("step mismatch")
    return train


def main():
    from functools import partial

    import torch

    torch.set_num_threads(2)
    report = {"plan": plan(), "steps": {}}
    write(OUT / "refined.json", report["plan"])
    data = g14_fit.load(g14_fit.network(g14_fit.START)[0])
    previous = g14_fit.update
    with registered():
        try:
            for k in DOSES:
                ledger = []
                g14_fit.update = partial(update, ledger)
                g14_fit.fit(k, data)
                report["steps"][k] = ledger
        finally:
            g14_fit.update = previous
    write(REPORT, report)
    verify()


if __name__ == "__main__":
    main()
