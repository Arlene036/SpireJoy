"""Post hoc paired action test. Hold the observation and continuation policy fixed."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import HEROES, STREAM, encode
from g26_model import Scratch, batch
from g30_eval import OUT, POLICIES, lock
from g30_pair_eval import CHECK
from g30_rollout import collect


def sample(job):
    root, h, s = job
    _, rows = collect(
        POLICIES["settled"], h, s, STREAM, root / f"{h}-{s}", arm="settled"
    )
    return [r for r in rows if "tactics" in r]


@torch.no_grad()
def score(rows, nets):
    results = {k: Counter() for k in nets}
    rows = sorted(rows, key=lambda x: x["n_tok"])
    for i in range(0, len(rows), 48):
        items = rows[i : i + 48]
        b, e, z, m = batch(items)
        for k, net in nets.items():
            pred = net(b, e).masked_fill(~m, -1e7)
            if k == "settled" and (
                (pred - z).abs().max() > 5e-4 or not pred.argmax(1).equal(z.argmax(1))
            ):
                raise ValueError("mismatched factual policy")
            for r, logits in zip(items, pred, strict=True):
                opts = r["tactics"]
                v = torch.tensor([int(o["clear"]) for o in opts], dtype=torch.float64)
                q = 0.45 * v + 0.20 * torch.tensor(
                    [o["joy"] for o in opts], dtype=torch.float64
                )
                p = logits[: len(opts)].double().softmax(0)
                best = int(p.argmax())
                results[k].update(
                    menus=1,
                    clear_possible=int(v.max()),
                    differing_clear=int(v.max() != v.min()),
                    top_clear=int(v[best]),
                    sampled_clear=float(p @ v),
                    expected_q=float(p @ q),
                    top_q=float(q[best]),
                    top_below_best=int(q[best] < q.max() - 1e-8),
                    extreme=int(float(p.max()) >= 0.995),
                )
    return results


def main():
    torch.set_num_threads(1)
    POLICIES["rank"] = OUT / "rank" / "step64"
    nets = {}
    for k in ("settled", "rank"):
        net = Scratch()
        net.load_state_dict(
            torch.load(
                POLICIES[k] / "scratch.pt", map_location="cpu", weights_only=True
            )
        )
        nets[k] = net.eval()
    result = {"locks": {k: lock(k) for k in nets}}
    source = json.loads(Path("results/graph30-pair.json").read_text())
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(5) as pool:
        for h in HEROES:
            groups = pool.map(sample, [(Path(tmp), h, s) for s in CHECK])
            result[h] = score([v for rows in groups for v in rows], nets)
            ref = source["signal"]["settled"][h]
            if (
                result[h]["settled"]["top_below_best"] != ref["different"]
                or result[h]["settled"]["menus"] != ref["menus"]
            ):
                raise ValueError("different state set")
            print(h, result[h], flush=True)
    Path("results/graph30-fixed.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
