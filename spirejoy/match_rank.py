"""One bounded build-head fit using only four-repeat simulated menus.

No holdout outcomes, card vocabulary, human picks or card-specific weights.
Use cached last-block activations, so the exported policy format is unchanged.
"""

import json
import time
from collections import Counter
from copy import deepcopy

import numpy as np

from match_trial import RANK, ROOT, SCHEDULE
from pulse_fit import ARMS, STARTS
from pulse_reward import Pulse
from v9_collect import ROLES, digest, read, weights
from v9_data import decode, load_parent, pairs
from vector_pilot import inputs

STEPS = 60
RATE = 0.001
TV_LIMITS = (0.10, 0.03)


def discovery():
    """Only discovery repeats 0 through 3 provide gradients."""
    rules = {role: Pulse(role) for role in ROLES}
    for task in inputs():
        role, start, _ = task
        _, rows, _, grids = load_parent(task, None, taste=rules[role])
        for i, grid in grids.items():
            yield role, start, rows[i], grid


def comparisons(records, alpha):
    """Balance roles, then state, then eligible pairs within the state."""
    selected = [(role, i, pairs(g, alpha)) for i, (role, _, _, g) in enumerate(records)]
    counts = Counter(role for role, _, group in selected if group)
    if set(counts) != set(ROLES):
        raise ValueError("missing comparison group")
    return [
        (i, a, b, 1 / (len(ROLES) * counts[role] * len(group)))
        for role, i, group in selected
        for a, b in group
    ]


def guards(source=SCHEDULE):
    """Public states from the matched natural runs, no outcome labels."""
    reward, other = [], []
    for role in ROLES:
        for i in STARTS:
            path = source / f"{role}-{i}.gz"
            g, *branches = read(path)
            root = branches[0]["fork"][0]
            rows = [
                r
                for r in decode(path.with_suffix(".bin"))
                if r["index"] < g["end"]
                and r["index"] != root
                and not r["is_combat"]
                and r["n_classes"] > 1
            ]
            for dest, draft in ((reward, True), (other, False)):
                pool = [r for r in rows if (r["dtype"] == 10) == draft]
                # Uniformly spaced snapshots avoid overcounting long games.
                for j in np.linspace(0, len(pool) - 1, min(8, len(pool)), dtype=int):
                    dest.append(pool[j])
    if not reward or not other:
        raise ValueError("empty anchors")
    return reward, other


def cache(model, rows):
    """Capture exactly what the current PPO model passes to its build head."""
    import torch

    from v8_model import pack

    head = model.base.head_ooc
    all_x = []
    expected = []
    indices = []
    counts = torch.tensor([r["n_classes"] for r in rows])
    mask = torch.arange(int(counts.max()))[None, :] < counts[:, None]
    order = sorted(range(len(rows)), key=lambda i: rows[i]["n_tok"])
    captured = []
    hook = head.register_forward_pre_hook(lambda m, x: captured.append(x))
    try:
        with torch.no_grad():
            for off in range(0, len(rows), 24):
                ids = order[off : off + 24]
                b = pack([rows[i] for i in ids])
                logits = model(b, False)[0]
                option, state, kind = captured.pop()
                keep = b.opt_mask
                all_x.append(
                    (
                        option[keep],
                        state[:, None, :].expand_as(option)[keep],
                        kind[keep],
                    )
                )
                expected.append(logits[keep])
                ii, jj = keep.nonzero(as_tuple=True)
                indices.append((torch.tensor(ids)[ii], jj))
    finally:
        hook.remove()
    x = [torch.cat(parts) for parts in zip(*all_x, strict=True)]
    ij = tuple(torch.cat(parts) for parts in zip(*indices, strict=True))

    def forward():
        scores = head(x[0][:, None, :], x[1], x[2][:, None, :])[:, 0]
        out = scores.new_full(mask.shape, -torch.inf)
        out[ij] = scores
        return out

    with torch.no_grad():
        z = forward()
        if not torch.equal(z.isfinite(), mask) or not torch.allclose(
            z[ij], torch.cat(expected), atol=0.0001, rtol=0.00001
        ):
            raise ValueError("cached logits changed")
    return forward, z, mask


def choose(trace, limits=TV_LIMITS):
    """Choose only by discovery loss and trust-region constraints."""
    feasible = [
        m for m in trace if all(v <= t for v, t in zip(m["tv"], limits, strict=True))
    ]
    return min(feasible, key=lambda m: m["loss"])


def optimize(model, records, anchors, alpha, *, end_head=None):
    import torch
    from torch.nn.functional import softplus

    reward, other = anchors
    head = model.base.head_ooc
    rows = [r for _, _, r, _ in records] + reward + other
    n, m = len(records), len(records) + len(reward)
    selection = comparisons(records, alpha)
    i, a, b, w = [torch.tensor(xs) for xs in zip(*selection, strict=True)]
    forward, old, mask = cache(model, rows)
    ref = old.softmax(1)
    old_log = old.log_softmax(1).masked_fill(~mask, 0)
    opt = torch.optim.Adam(head.parameters(), lr=RATE)
    history = []
    state = None
    for t in range(STEPS + 1):
        z = forward()
        gap = z[i, a] - z[i, b]
        pref = torch.dot(w, softplus(-gap))
        kl = (ref * (old_log - z.log_softmax(1).masked_fill(~mask, 0))).sum(1)
        loss = pref + 0.5 * kl[n:m].mean() + 1.5 * kl[m:].mean()
        if not torch.isfinite(loss):
            raise ValueError("non-finite preference loss")
        with torch.no_grad():
            tv = (z.softmax(1) - ref).abs().sum(1) / 2
            row = {
                "step": t,
                "loss": float(loss),
                "ranking": float(pref),
                "preferred": int((gap > 0).sum()),
                "changed": int((z[:n].argmax(1) != old[:n].argmax(1)).sum()),
                "tv": [float(tv[n:m].mean()), float(tv[m:].mean())],
            }
            history.append(row)
            if choose(history) is row:
                state = deepcopy(head.state_dict())
        if t < STEPS:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
    if end_head is not None:
        # Diagnostic only. Never use held-out accuracy to select the step.
        end_head.update(deepcopy(head.state_dict()))
    head.load_state_dict(state)
    best = choose(history)
    return {
        "steps": STEPS,
        "rate": RATE,
        "trust_limits": TV_LIMITS,
        "menus": n,
        "pairs": len(selection),
        "rated_menus": len(set(i.tolist())),
        "anchors": [len(reward), len(other)],
        "initial": history[0],
        "selected": best,
        "end": history[-1],
    }


def tune(arm, base):
    import torch

    from v9_train import restore

    torch.set_num_threads(1)
    torch.manual_seed(96731)
    folder = RANK / arm
    if (folder / "summary.json").exists():
        raise FileExistsError(folder)
    start = time.monotonic()
    model, opt = restore(ROOT / arm)
    model.eval()
    summary = optimize(model, list(discovery()), guards(), ARMS[arm])
    # The PPO moments of the replaced head no longer describe these parameters.
    for p in model.base.head_ooc.parameters():
        opt.state.pop(p, None)
    folder.mkdir(exist_ok=True, parents=True)
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict()},
        folder / "joint.pt",
    )
    for j, p in enumerate(weights(folder)):
        model.export(p, bool(j), "pulse-rank-" + arm)
    # Only the build policy readout may change. The two E2EW headers differ.
    old = torch.load(ROOT / arm / "joint.pt", weights_only=True, map_location="cpu")[
        "model"
    ]
    if any(
        not torch.equal(x, old[k])
        for k, x in model.state_dict().items()
        if not k.startswith("base.head_ooc.")
    ):
        raise ValueError("non-head parameters changed")
    summary.update(seconds=time.monotonic() - start, source=base["actors"])
    doc = dict(base, rank=summary, actors=[digest(p) for p in weights(folder)])
    tmp = folder / "tmp.json"
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False))
    tmp.replace(folder / "summary.json")
    print(json.dumps(summary, indent=2))
