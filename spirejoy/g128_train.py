"""Train both private blocks with equal opening weight, then cross them exactly."""

from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from shutil import copyfile

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g128_data as data
import g128_play as play
from g26_eval import HEROES, encode, identity
from g26_model import batch
from g26_train import checkpoint
from g69_policy import project
from g76_train import read_net
from g120_train import SCOPES
from g128_objective import advantages, component, draft_target, scales
from v8_collect import digest

OUT = Path("results/graph128-training.json")
PRIVATE = {"build": SCOPES[10], "combat": SCOPES[1]}
LR = {"build": 0.0006, "combat": 0.0003}
EPOCHS = 4
WIDTH = 16
CHUNK = 128


def locks():
    return data.files() | {
        str(f): digest(Path(f))
        for f in (
            data.mark("train"),
            "g128_objective.py",
            "g128_play.py",
            "g128_train.py",
            "g127_return.py",
            "g26_model.py",
            "g26_train.py",
            "g69_policy.py",
            "g74_model.py",
            "g76_train.py",
            "g120_train.py",
        )
    }


def optimize(net):
    net.requires_grad_(False)
    return torch.optim.Adam(
        [
            {
                "params": [
                    v.requires_grad_(True)
                    for n, v in net.named_parameters()
                    if n.startswith(tags)
                ],
                "lr": LR[k],
            }
            for k, tags in PRIVATE.items()
        ],
        eps=1e-6,
    )


def logits(net, x, pad, pos, kind, edge, combat):
    mask = (~pad)[:, None, None, :]
    base = net.base
    if combat:
        h = base.norm(base.blocks[1](x, mask))
        head = base.head_combat
    else:
        h = net.norm(net.build(x, mask))
        head = base.head_ooc
    opts = h.gather(1, pos[..., None].expand(-1, -1, h.size(2)))
    z = head(opts, h[:, 0], base.kind(kind))
    if combat:
        return (z + edge[..., 0]) / 0.30
    return project(z, edge @ net.edges, kind.eq(17), 0.35)


@torch.no_grad()
def features(ref, rows, combat, errors):
    # Every trainable layer is downstream of this shared, frozen representation.
    b, e, z, m = batch(rows)
    if not b.is_combat.eq(combat).all() or (not combat and not b.dtype.eq(10).all()):
        raise ValueError("wrong tower")
    base = ref.base
    x = base.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
    x = base.blocks[0](x, (~b.pad)[:, None, None, :])
    y = logits(ref, x, b.pad, b.cls_pos, b.cls_kind, e, combat)
    gaps = (y - z)[m].abs().max().item()
    prob = (
        (
            y.masked_fill(~m, -1e7).log_softmax(1)
            - z.masked_fill(~m, -1e7).log_softmax(1)
        )[m]
        .abs()
        .max()
        .item()
    )
    if not max(gaps, prob) < 5e-4:
        raise ValueError(("logit mismatch", gaps, prob))
    key = "combat" if combat else "draft"
    errors[key] = max(errors[key], gaps)
    errors[key + "_logp"] = max(errors[key + "_logp"], prob)
    result = []
    for i, r in enumerate(rows):
        # The public collator removes unavailable tokens before padding.
        k, n = r["n_classes"], int((~b.pad[i]).sum())
        if not b.pad[i, n:].all() or b.pad[i, :n].any() or b.cls_pos[i, :k].max() >= n:
            raise ValueError("noncontiguous padding")
        result.append(
            (
                x[i, :n].clone(),
                b.cls_pos[i, :k].clone(),
                b.cls_kind[i, :k].clone(),
                e[i, :k].clone(),
                z[i, :k].clone(),
            )
        )
    again, old, pad = unpack(result)
    new = logits(ref, *again, combat).masked_fill(pad, -1e7)
    drift = float((new.log_softmax(1) - old.log_softmax(1))[~pad].abs().max())
    if not drift < 5e-4:
        raise ValueError("repacked probability mismatch")
    errors[key + "_repacked"] = max(errors[key + "_repacked"], drift)
    return result


def unpack(inputs):
    x, pos, k, e, z = zip(*inputs, strict=True)

    def pad(xs, zero=0):
        return pad_sequence(xs, batch_first=True, padding_value=zero)

    def invalid(xs):
        sizes = torch.tensor([len(a) for a in xs])
        return torch.arange(int(sizes.max()))[None, :] >= sizes[:, None]

    return (pad(x), invalid(x), pad(pos), pad(k), pad(e)), pad(z, -1e7), invalid(z)


def prepare(part, ref, limit=None):
    stats = {h: Counter() for h in HEROES}
    samples = []
    errors = Counter()
    grids = defaultdict(list)
    for i, s in enumerate(part):
        if limit and i >= limit:
            break
        h = s["hero"]
        counts = stats[h]
        counts[s["status"]] += 1
        counts["assigned_" + str(s["ordinal"])] += 1
        if s["status"] != "complete":
            continue
        y = np.array(s["ys"])
        q, v = component(y)
        n = s["n"]
        if (
            n != q.shape[1]
            or len(s["combat"]) != 3
            or any(len(t) != n for t in s["combat"])
        ):
            raise ValueError("incomplete menu")
        grids[h].append(y)
        a = advantages(v)
        counts.update(
            options=n,
            wins=int(y[:, :, 6].sum()),
            first_wins=int(v[:, :, 0].sum()),
            variation=int(np.ptp(v[:, :, 0], axis=0).sum() > 0),
            complete_trials=3 * n,
        )
        r = data.thaw(s["row"])
        case = features(ref, [r], False, errors)[0]
        p = np.asarray(s["prob"])
        if np.max(abs(case[-1].softmax(0).numpy() - p)) >= 5e-5:
            raise ValueError("draft drift")
        raw = []
        labels = []
        for rep, arms in enumerate(s["combat"]):
            for j, actions in enumerate(arms):
                if not actions:
                    counts["no_action"] += 1
                    continue
                for item in actions:
                    u = data.thaw(item)
                    raw.append(u)
                    labels.append((u["a"], a[rep, j], 1 / (3 * n * len(actions))))
        counts["sampled_actions"] += len(raw)
        items = features(ref, raw, True, errors) if raw else []
        samples.append((h, case, q, p, list(zip(items, labels, strict=True))))
        if len(samples) % 100 == 0:
            print(len(samples), "openings encoded", flush=True)
    norms = {h: scales(grids[h]) for h in HEROES}
    ready = []
    for h, case, q, p, trials in samples:
        tau, rms = norms[h]
        targets = np.stack(
            [draft_target(q[:, :, i], p, tau[i]) for i in range(2)], axis=1
        )
        ready.append(
            (
                (case, torch.tensor(targets, dtype=torch.float32)),
                [(x, k, a / rms, w) for x, (k, a, w) in trials],
            )
        )
    return ready, {
        "heroes": stats,
        "scales": {k: v.tolist() for k, v in norms.items()},
        "errors": errors,
    }


def draft_loss(z, mask, targets):
    lp = z.masked_fill(mask, -1e7).log_softmax(1)
    return (torch.xlogy(targets, targets) - targets * lp).sum(1).mean()


def combat_loss(z, old, mask, actions, a, weights):
    lp = z.masked_fill(mask, -1e7).log_softmax(1)
    prev = old.masked_fill(mask, -1e7).log_softmax(1)
    diff = lp - prev
    ratio = diff.gather(1, actions[:, None]).squeeze(1).exp()
    clip = torch.minimum(a * ratio, a * ratio.clamp(0.8, 1.2))
    kl = -(prev.exp() * diff).sum(1)
    return torch.stack(
        [
            (-clip * weights).sum(),
            (kl * weights).sum(),
            (((ratio - 1).abs() > 0.2) * weights).sum(),
        ]
    )


def step(group, nets, opts):
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    totals = {k: np.zeros(4) for k in nets}
    cases, targets = zip(*(d for d, _ in group), strict=True)
    args, _, mask = unpack(cases)
    truth = pad_sequence(targets, batch_first=True)
    for i, (k, net) in enumerate(nets.items()):
        loss = draft_loss(logits(net, *args, False), mask, truth[:, :, i])
        totals[k][0] = float(loss.detach())
        (0.5 * loss).backward()
    items = sorted(
        [t for _, trials in group for t in trials], key=lambda x: len(x[0][0])
    )
    for start in range(0, len(items), CHUNK):
        cases, actions, adv, weights = zip(*items[start : start + CHUNK], strict=True)
        args, old, mask = unpack(cases)
        w = torch.tensor(weights, dtype=torch.float32) / len(group)
        a = torch.tensor(np.array(adv), dtype=torch.float32)
        for i, (k, net) in enumerate(nets.items()):
            loss = combat_loss(
                logits(net, *args, True), old, mask, torch.tensor(actions), a[:, i], w
            )
            totals[k][1:] += loss.detach().numpy()
            (0.5 * (loss[0] + 0.05 * loss[1])).backward()
    for k, net in nets.items():
        for param in opts[k].param_groups:
            torch.nn.utils.clip_grad_norm_(
                param["params"], 0.5, error_if_nonfinite=True
            )
        opts[k].step()
    return totals


def export(ref, nets):
    trained = nets["joint"].state_dict()
    for k, scope in (("build_only", "build"), ("combat_only", "combat")):
        net = read_net(data.PARENT)
        net.load_state_dict(
            {
                n: (trained[n] if n.startswith(PRIVATE[scope]) else p)
                for n, p in ref.state_dict().items()
            }
        )
        nets[k] = net
    info = {}
    for k, net in nets.items():
        changed = Counter()
        for name, x in net.state_dict().items():
            if not torch.equal(x, ref.state_dict()[name]):
                (tag,) = [t for t, v in PRIVATE.items() if name.startswith(v)]
                changed[tag] += 1
        want = {k.removesuffix("_only")} if k.endswith("_only") else set(PRIVATE)
        if set(changed) != want:
            raise ValueError("wrong intervention")
        root = play.folder(play.ARMS[k])
        checkpoint(net, root)
        if k.endswith("_only"):
            # Each E2EW file serializes both readouts, even the one unused in
            # this tower. Select the whole file of the correct donor so the
            # active tower is byte-identical. scratch.pt retains both active heads.
            for name in PRIVATE:
                src = (
                    play.folder(play.ARMS["joint"])
                    if k == name + "_only"
                    else data.PARENT
                )
                filename = name + ".e2ew"
                copyfile(src / filename, root / filename)
        info[k] = {
            "changed": changed,
            "weights": identity(root),
            "tensor": digest(root / "scratch.pt"),
        }
    before = identity(data.PARENT)
    for t in PRIVATE:
        for k in ("combat_only", "build_only"):
            expected = (info["joint"]["weights"] if k == t + "_only" else before)[t]
            if info[k]["weights"][t] != expected:
                raise ValueError("exported tower mismatch")
    return info


def train(samples, epochs):
    nets = {k: read_net(data.PARENT) for k in play.TRAINED}
    if tuple(nets) != ("survival", "joint"):
        raise ValueError("wrong label order")
    opts = {k: optimize(net) for k, net in nets.items()}
    logs = []
    for epoch in range(epochs):
        order = list(range(len(samples)))
        Random(128000 + epoch).shuffle(order)
        sums = {k: np.zeros(4) for k in nets}
        for i in range(0, len(order), WIDTH):
            group = [samples[j] for j in order[i : i + WIDTH]]
            results = step(group, nets, opts)
            for k, v in results.items():
                sums[k] += v * len(group)
        logs.append({k: (v / len(samples)).tolist() for k, v in sums.items()})
        print(epoch + 1, logs[-1], flush=True)
    return nets, logs


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = locks()
    ref = read_net(data.PARENT).requires_grad_(False)
    samples, stats = prepare(data.records("train"), ref)
    nets, logs = train(samples, EPOCHS)
    if locks() != start:
        raise ValueError("inputs changed")
    record = {
        "inputs": start,
        "data": stats,
        "lr": LR,
        "epochs": logs,
        "width": WIDTH,
        "steps": EPOCHS * ((len(samples) + WIDTH - 1) // WIDTH),
        "artifacts": export(ref, nets),
    }
    OUT.write_text(encode(record) + "\n")


if __name__ == "__main__":
    main()
