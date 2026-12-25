"""Compare graph strength and neural preferences without changing the reached menus."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import HEROES, STREAM, encode
from g26_model import Scratch, batch
from g27_graph import COEFS
from g31_fixed import combat
from g31_rollout import collect
from g32_eval import POLICIES, lock
from g32_probe import PRE
from g32_rollout import ARMS

FIXED = range(122020000, 122020128)


def sample(job):
    root, h, s = job
    _, rows, _ = collect(PRE, h, s, STREAM, root / f"{h}-{s}", False, True)
    return [r for r in rows if "edge" in r or "tactics" in r]


def draft(raw, base, prior, strong):
    before = int(base.argmax())
    after = int((base + 2 * prior).argmax())
    chosen = int(raw.argmax())
    normal = int((raw + prior).argmax())
    high = int((raw + 2 * prior).argmax())
    final = high if strong else normal
    p = raw.double().softmax(0)
    q = (raw + prior).double().softmax(0)
    t = (raw + 2 * prior).double().softmax(0)
    row = Counter(
        menus=1,
        different=int(prior.max() != prior.min()),
        normal=int(normal != chosen),
        high=int(high != chosen),
        step=int(high != normal),
        tv1=float((p - q).abs().sum() / 2),
        tv2=float((p - t).abs().sum() / 2),
        shift=float(((t - p) * prior.double()).sum()),
        extreme=int((t if strong else q).max() >= 0.995),
    )
    if before != after:
        row.update(
            conflicts=1,
            bare=int(chosen == after),
            revert=int(chosen == before),
            deployed=int(final == after),
            gap=float(raw[after] - raw[before]),
            prob=float(p[after]),
        )
    return row


@torch.no_grad()
def score(rows, nets):
    out = {k: {"combat": Counter(), "draft": Counter()} for k in nets}
    for tag in ("tactics", "edge"):
        part = sorted([r for r in rows if tag in r], key=lambda r: r["n_tok"])
        for i in range(0, len(part), 48):
            items = part[i : i + 48]
            b, e, z, m = batch(items)
            raw = {
                k: net(b, torch.zeros_like(e)).masked_fill(~m, -1e7)
                for k, net in nets.items()
            }
            prior = e @ torch.tensor(COEFS["strong"])
            if (raw["pre"] + prior - z).abs().max() > 5e-4:
                raise ValueError("parent replay error")
            for k, v in raw.items():
                if not torch.equal(
                    nets[k].edges,
                    torch.tensor(COEFS["strong"]) * (2 if k == "strong" else 1),
                ):
                    raise ValueError("wrong graph projection")
                for j, r in enumerate(items):
                    n = r["n_classes"]
                    if tag == "tactics":
                        out[k]["combat"].update(combat(r, v[j, :n]))
                    else:
                        out[k]["draft"].update(
                            draft(
                                v[j, :n], raw["pre"][j, :n], prior[j, :n], k == "strong"
                            )
                        )
                        if k == "strong":
                            out[k]["draft"].update(
                                {
                                    "other_" + str(level): int(
                                        (v[j, :n] + level * prior[j, :n]).argmax()
                                        != (
                                            raw["bridge"][j, :n] + level * prior[j, :n]
                                        ).argmax()
                                    )
                                    for level in (0, 1, 2)
                                }
                            )
    return out


def main():
    torch.set_num_threads(1)
    nets = {}
    for k in ("pre", *ARMS):
        net = Scratch()
        net.load_state_dict(
            torch.load(
                POLICIES[k] / "scratch.pt", map_location="cpu", weights_only=True
            )
        )
        nets[k] = net.eval()
    data = {"locks": {k: lock(k) for k in nets}}
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        for h in HEROES:
            jobs = [(Path(tmp), h, s) for s in FIXED]
            data[h] = score([r for rows in pool.map(sample, jobs) for r in rows], nets)
            print(h, data[h]["strong"]["draft"], flush=True)
    Path("results/graph32-fixed.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    main()
