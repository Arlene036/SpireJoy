"""Hold centered RMS fixed throughout offer ranking. No runtime adaptation."""

import json
import shutil
from copy import deepcopy
from pathlib import Path

from compass_fit import measure
from duet_fit import KL, RATE, SCALE, STEPS, TV, adapt, fold
from duet_fit import manifest as parent_manifest
from duet_joint import OBJECTIVES, checkpoint, config, load
from duet_trial import actors as previous
from pivot_data import extend, original
from pivot_trial import FIXED, NEW, ROOT
from soft_fit import actor_files
from tempo_data import SEED
from tempo_fit import preferences
from v9_collect import digest


def manifest():
    return {
        "parent": parent_manifest(),
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("pivot_fit", "pivot_extend", "pivot_data")
        },
    }


def parent(label):
    if label not in (*FIXED, *NEW):
        raise ValueError(label)
    return "duet_win" if label.endswith("_win") else "duet"


def validated(label):
    meta = json.loads((ROOT / label / "summary.json").read_text())
    source = parent(label)
    ext = meta["extension"]
    roles = ext.get("roles", {})
    if (
        meta["label"] != label
        or meta["head"] != manifest()
        or meta["objective"] != OBJECTIVES[source]
        or meta["actors"] != list(map(digest, actor_files(ROOT / label)))
        or meta["actors"][:2] != list(map(digest, previous(source)[:2]))
        or meta["ppo"] != digest(checkpoint(source))
        or meta["rank"]["selected"]["tv"] > TV
        or abs(meta["rank"]["rms_ratio"] - 1) > 1e-5
        or meta["training"]["menus"] != 307
        or bool(ext) != (label in NEW)
        or meta["rank_menus"] != (355 if label in NEW else 307)
        or meta["rank_options"] != 1234 + sum(v["options"] for v in roles.values())
        or len(meta["updates"]) != 3
        or meta["rank"]["final"]["step"] != STEPS
    ):
        raise ValueError("stale or invalid Pivot weights")
    return meta


def norm(z, mask):
    """Frobenius norm across legal actions after removing per-menu offsets."""
    if not mask.any(1).all() or not z[mask].isfinite().all():
        raise ValueError("empty or non-finite menu")
    x = z.masked_fill(~mask, 0)
    size = (
        (x - x.sum(1, keepdim=True) / mask.sum(1, keepdim=True))
        .masked_fill(~mask, 0)
        .norm()
    )
    if not 0 < size or not size.isfinite():
        raise ValueError("degenerate score scale")
    return size


def project(raw, mask, n, target):
    if not raw[~mask].isneginf().all():
        raise ValueError("changed legal set")
    gain = target / norm(raw[n:], mask[n:])
    scaled = raw.masked_fill(~mask, 0) * gain
    return scaled.masked_fill(~mask, float("-inf")), gain


def learn(forward, head, z0, mask, n, terms):
    import torch

    if not (0 < n < len(mask) and mask.any(1).all() and terms):
        raise ValueError("need training and regularization menus")
    idx, a, b, w = [
        torch.tensor(xs, dtype=d)
        for xs, d in zip(
            zip(*terms, strict=True),
            (torch.long, torch.long, torch.long, z0.dtype),
            strict=True,
        )
    ]
    if (
        idx.min() < 0
        or idx.max() >= n
        or a.min() < 0
        or b.min() < 0
        or not mask[idx, a].all()
        or not mask[idx, b].all()
        or (a == b).any()
        or not (w > 0).all()
        or abs(w.sum().item() - 1) > 1e-5
    ):
        raise ValueError("invalid ranking pair")
    params = adapt(head)
    opt = torch.optim.AdamW(params, lr=RATE, weight_decay=0.01)
    safe = mask[n:]
    ref = (SCALE * z0[n:]).log_softmax(1)
    p = ref.exp()
    ref = ref.masked_fill(~safe, 0)
    target = norm(SCALE * z0[n:], safe).detach()
    best = None
    hist = {}
    for step in range(STEPS + 1):
        z, gain = project(forward(), mask, n, target)
        if not torch.equal(mask, z.isfinite()):
            raise ValueError("changed legal set")
        rank = (w * torch.nn.functional.softplus(z[idx, b] - z[idx, a])).sum()
        lp = z[n:].log_softmax(1).masked_fill(~safe, 0)
        kl = (p * (ref - lp)).sum(1).mean()
        loss = rank + KL * kl
        if not torch.isfinite(loss):
            raise ValueError("non-finite objective")
        with torch.no_grad():
            tv = (0.5 * (p - z[n:].softmax(1)).abs().sum(1)).mean().item()
            row = {
                "step": step,
                "gain": gain.item(),
                "loss": loss.item(),
                "rank": rank.item(),
                "kl": kl.item(),
                "tv": tv,
            }
            if step == 0:
                if not torch.allclose(z[mask], (SCALE * z0)[mask], atol=1e-5):
                    raise ValueError("unverified initial policy")
                hist["initial"] = row
            if tv <= TV and (best is None or row["loss"] < hist["selected"]["loss"]):
                hist["selected"] = row
                best = deepcopy(head.state_dict())
            if step == STEPS:
                hist["final"] = row
                break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        head.load_state_dict(best)
        before, gain = project(forward(), mask, n, target)
        fold(head)
        head.out.weight.mul_(gain)
        head.out.bias.mul_(gain)
        z = forward()
        if not torch.allclose(z, before, atol=1e-5):
            raise ValueError("folding changed logits")
    hist["rms_ratio"] = (norm(z[n:], safe) / target).item()
    hist["learnable"] = sum(p.numel() for p in params)
    hist["training"] = measure(z[:n], z0[:n])
    hist["guard"] = measure(z[n:], z0[n:])
    return hist


def fit(label, menus, guards, info, suffix, extension):
    import torch

    from match_rank import cache
    from switch_fit import restore

    source = parent(label)
    state = load(source, info)
    model, _ = restore()
    model.load_state_dict(state["model"])
    model.eval()
    draft = deepcopy(model)
    head = draft.base.head_ooc
    head.out = draft.draft_out
    del draft.draft_out
    forward, z0, mask = cache(draft, [r[3] for r in menus] + guards)
    pairs, profile = preferences(menus, OBJECTIVES[source])
    torch.manual_seed(SEED)
    stats = learn(forward, head, z0, mask, len(menus), pairs)
    folder = ROOT / label
    folder.mkdir(exist_ok=True)
    files = actor_files(folder)
    for src, dest in zip(previous(source)[:2], files[:2], strict=True):
        shutil.copyfile(src, dest)
    draft.export(files[2], False, label + "-rank")
    meta = {
        "label": label,
        "objective": OBJECTIVES[source],
        "training": info,
        "extension": extension,
        "rank_menus": len(menus),
        "rank_options": sum(len(m[5]) for m in menus),
        "updates": state["updates"],
        "head": manifest(),
        "ppo": digest(checkpoint(source)),
        "reference": config()["parent"]["pulse"],
        "actors": list(map(digest, files)),
        "rank": stats,
        "comparisons": profile,
        "paired": suffix,
    }
    temp = folder / "summary.tmp"
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    temp.replace(folder / "summary.json")
    validated(label)
    print(label, stats, flush=True)


def run(data):
    from duet_review import save_menus

    keys, base, old, guards, info, cross = data
    for label in FIXED:
        fit(label, old, guards, info, cross, {})
    fresh, extra, extension = extend(keys)
    for label in NEW:
        fit(label, old + extra, guards, info, cross, extension)
    save_menus(keys + fresh, base + extra, old + extra, info, root=ROOT)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    run(original())
