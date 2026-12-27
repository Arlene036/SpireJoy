"""Recompute combat policies on the same Full boss decisions with fixed search scores."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g53_screen import execute
from g55_bank import offset
from g56_policy import offset as bonus
from g65_panel import paired
from g69_policy import policy
from g76_schedule import HOLD
from g77_play import ARMS, BASE, folder
from g77_runtime import settings, stamp
from g77_train import read_net
from v8_collect import digest
from v9_data import decode


def capture(item):
    (h, s, _, cut, _), expected = item
    c, e = settings("full", h, s, False)
    e.update(SPIRE_PREFIX62=encode(cut), SPIRE_TRAIL54="1")
    with TemporaryDirectory(dir=BASE) as tmp:
        out = Path(tmp) / "snap"
        c[5:7] = ["trace-cal", out]
        g = json.loads(execute(c, e).stdout)
        f = offset(g, len(cut), True)
        b = g["bosses"][str(f)]
        if (
            expected["hero"] != h
            or expected["opening"] != s
            or b["boss"] != expected["boss"]
            or b["cleared"] != expected["clear"]
            or g["trace54"][: len(cut)] != cut
            or g["retry"]
            or g["practice"]
            or b["turns"] != expected["turns"]
        ):
            raise ValueError("unmatched fight")
        probes = {p[0]: p for p in g["probes51"] if p[1] == f}
        rows = []
        for r in decode(out):
            if r["index"] not in probes:
                continue
            p = probes.pop(r["index"])
            if not r["is_combat"] or r["dtype"] != p[3]:
                raise ValueError("unmatched row")
            edge = np.zeros((r["n_classes"], 10), np.float32)
            edge[:, 0] = bonus(p[5])
            r["edge"] = edge
            rows.append(r)
        if probes or not rows or rows[0]["a"] != expected["first"]:
            raise ValueError("factual disagreement")
        return h, b["act"], rows


def tv(p, q):
    return (p - q).abs().sum(1) / 2


def coarse_kl(t, a, kinds):
    """Marginal KL for play, end turn, potion, and in-combat choice families."""
    # Contract ids in sts2-e2e/src/contracts.rs. Padding carries zero mass.
    group = torch.tensor([0, 1, 1, 2, 3, 3, 4, 4, 5], device=t.device)[kinds.long()]

    def marginal(p):
        return p.new_zeros((len(p), 6)).scatter_add_(1, group, p)

    x, y = marginal(t), marginal(a)
    return (x * (x.clamp_min(1e-30).log() - y.clamp_min(1e-30).log())).sum(1)


@torch.no_grad()
def measure(models, rows):
    out = []
    for i in range(0, len(rows), 48):
        b, e, z, m = batch(rows[i : i + 48])
        full, raw = policy(models["full"], b, e, "split")
        base, pre = policy(models["strict"], b, e, "split")
        if not torch.allclose(full[m], z[m], rtol=0, atol=5e-4):
            raise ValueError("different combat logits")

        def soft(x, m=m):
            return x.masked_fill(~m, -1e7).softmax(1)

        p, q, u, v = map(soft, (full, base, raw, pre))
        top = p.argmax(1)
        target = soft(e[..., 0])

        def test(a, legal=m, t=target):
            kl = (t * (t.clamp_min(1e-30).log() - a.clamp_min(1e-30).log())).sum(1)
            # Ties in search receive equal fractional credit.
            leaders = legal & ((t.max(1, keepdim=True).values - t).abs() < 1e-7)
            hit = leaders.gather(1, a.argmax(1)[:, None]).float().squeeze(
                1
            ) / leaders.sum(1)
            return kl, hit

        # Aggregate mass on tied maxima. All-tied rows have zero amplification.
        best = m & ((target.max(1, keepdim=True).values - target).abs() < 1e-7)
        amp_full = ((p - target) * best).sum(1)
        amp_strict = ((q - target) * best).sum(1)
        half = soft(raw + 0.5 * e[..., 0])
        amp_half = ((half - target) * best).sum(1)
        newkl, newhit = test(u)
        oldkl, oldhit = test(v)
        kinds = b.cls_kind.masked_fill(~m, 0)
        newco = coarse_kl(target, u, kinds)
        oldco = coarse_kl(target, v, kinds)
        if ((newco - newkl) > 1e-5).any() or ((oldco - oldkl) > 1e-5).any():
            raise ValueError("chain rule violation")

        out.append(
            torch.stack(
                [
                    amp_full,
                    amp_strict,
                    amp_full - amp_strict,
                    amp_half,
                    newco,
                    oldco,
                    newkl - newco,
                    oldkl - oldco,
                    (newkl - newco) - (oldkl - oldco),
                    newkl,
                    oldkl,
                    newkl - oldkl,
                    newhit,
                    oldhit,
                    newhit - oldhit,
                    tv(p, q),
                    tv(u, v),
                    tv(p, u),
                    (top != q.argmax(1)).float(),
                    (u.argmax(1) != v.argmax(1)).float(),
                    (top != u.argmax(1)).float(),
                    p.max(1).values,
                    u.max(1).values,
                ],
                1,
            )
        )
    y = torch.cat(out).double().mean(0).tolist()
    names = (
        "amp_full",
        "amp_strict",
        "amp_diff",
        "amp_half",
        "family_full",
        "family_strict",
        "inside_full",
        "inside_strict",
        "delta_inside",
        "full_kl",
        "strict_kl",
        "delta_kl",
        "full_hit",
        "strict_hit",
        "delta_hit",
        "update",
        "raw_update",
        "search",
        "flip",
        "raw_flip",
        "search_flip",
        "peak",
        "raw_peak",
    )
    return dict(zip(names, y, strict=True))


def main(n):
    torch.set_num_threads(1)
    models = {k: read_net(folder(ARMS[k])) for k in ("full", "strict")}
    path = BASE / "full.exam"
    with path.open() as f:
        if json.loads(next(f))["policy"] != stamp("full"):
            raise ValueError("stale header")
        examples = list(map(json.loads, f))
    jobs = list(zip(json.loads(HOLD.read_text()), examples, strict=True))
    data = defaultdict(list)
    with ThreadPoolExecutor(n) as pool:
        for i in range(0, len(jobs), 16):
            for h, t, rows in pool.map(capture, jobs[i : i + 16]):
                data[h, t].append((len(rows), measure(models, rows)))
            if (i + 16) % 128 == 0:
                print(i + 16, flush=True)

    def stats(a):
        return {
            "fights": len(a),
            "decisions": sum(v for v, _ in a),
            "means": {k: paired([r[k] for _, r in a]) for k in a[0][1]},
        }

    result = {
        "code": digest(Path(__file__)),
        "log": digest(path),
        "policies": {k: stamp(k) for k in models},
        "heroes": {h: {str(t): stats(data[h, t]) for t in (1, 2)} for h in HEROES},
    }
    Path("results/graph77-search.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
