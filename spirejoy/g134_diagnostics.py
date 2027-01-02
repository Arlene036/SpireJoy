"""Measure changed actions and nested returns on unused, complete legal-action trees."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g134_play as play
import g134_train as train
from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g120_fit import conflict
from g128_train import logits, unpack
from g134_target import backup, policy_value
from v8_collect import digest


def tv(p, q):
    return float(0.5 * np.abs(p - q).sum())


def switched(p, q):
    return int(np.argmax(p) != np.argmax(q))


@torch.no_grad()
def predict(nets, data):
    for tag, sample in data.items():
        combat = tag == "combat"
        rows = [r for top in sample for r in [top, *top["children"].values()]]
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            args, _, mask = unpack([u["case"] for u in batch])
            for k, net in nets.items():
                factors = (1.0, 0.0) if combat or k != "chain" else (1.0, 0.0, 4.0)
                for factor in factors:
                    y = logits(net, *args[:-1], args[-1] * factor, combat)
                    all_p = y.double().masked_fill(mask, -1e7).softmax(1).numpy()
                    code = k if factor == 1 else k + str(int(factor))
                    for r, p in zip(batch, all_p, strict=True):
                        r.setdefault("dist", {})[code] = p[: len(r["p"])]
            for r in batch:
                d = r["dist"]
                if not np.allclose(d["guard"], r["p"], atol=2e-5, rtol=0):
                    raise ValueError("changed parent distribution")
                if not combat:
                    take = r["case"][2].eq(17).numpy()
                    if any(
                        not np.allclose(
                            d["chain"][~take], d["chain" + k][~take], rtol=0, atol=4e-6
                        )
                        for k in ("0", "4")
                    ):
                        raise ValueError("changed non-card probability")
                    if not all(
                        np.allclose(d[k], d["chain"], atol=1e-6)
                        for k in ("solo", "split")
                    ):
                        raise ValueError("unmatched build")


def value(t, main, follow, signal="q"):
    return policy_value(
        t[signal],
        t["dist"][main],
        {
            a: (child[signal], child["dist"][follow])
            for a, child in t["children"].items()
        },
    )


def effects(t, a, b):
    ref = value(t, b, b)
    middle = value(t, a, b)
    final = value(t, a, a)
    return {
        "play": middle - ref,
        "follow": final - middle,
        "total": final - ref,
        "unweighted_follow": float(
            np.mean(
                [
                    ((ch["dist"][a] - ch["dist"][b]) @ ch["q"].mean(0))
                    for ch in t["children"].values()
                ]
            )
        )
        if t["children"]
        else 0.0,
    }


def tree(t, scale):
    d = t["dist"]
    p = d["guard"]
    info = {}
    for k in play.NEW:
        y = t["labels"][k].numpy()
        info[k + "/tv"] = tv(d[k], p)
        info[k + "/switch"] = switched(d[k], p)
        info[k + "/raw_switch"] = switched(d[k + "0"], d["guard0"])
        info[k + "/tail"] = float(np.maximum(d[k] - p, 0)[p < 0.001].sum())
        info[k + "/requested"] = float(np.maximum(y - p, 0)[p < 0.001].sum())
        info[k + "/sharp"] = int(d[k].max() >= 0.995)
    info["guard/sharp"] = int(p.max() >= 0.995)
    info["empty"] = int(t["q"].max() == 0)
    info["flat"] = int(np.ptp(t["q"].mean(0)) < 1e-8)
    info["flat_pulse"] = int(np.ptp(t["pulse"].mean(0)) < 1e-8)
    info["recovered"] = int(info["flat"] and not info["flat_pulse"])
    info["label_tv"] = tv(t["labels"]["chain"].numpy(), t["labels"]["split"].numpy())
    info["label_top"] = switched(
        t["labels"]["chain"].numpy(), t["labels"]["split"].numpy()
    )
    info["split_top"] = switched(d["chain"], d["split"])
    info["split_tv"] = tv(d["chain"], d["split"])
    if t["tag"] == "child":
        tau = scale[train.group_key(t, "q")]
        info["crossfit"] = float(
            np.mean(backup(t["q"], p, tau, True) - backup(t["q"], p, tau, False))
        )
        info["spread"] = float(np.ptp(t["q"].mean(0)))
        for k in play.NEW:
            info[k + "/local"] = float(t["q"].mean(0) @ (d[k] - p))
        return info
    for a, b in (
        ("solo", "guard"),
        ("split", "solo"),
        ("chain", "split"),
        ("chain", "guard"),
        ("pulse", "chain"),
    ):
        for key, v in effects(t, a, b).items():
            info[a + "-" + b + "/" + key] = v
    if t["tag"] == "draft":
        for a, b in (("chain", "chain0"), ("chain4", "chain")):
            info[a + "-" + b + "/move"] = switched(d[a], d[b])
            info[a + "-" + b + "/delta"] = value(t, a, a) - value(t, b, b)
    return info


def alternatives(t):
    """Local reranking diagnostic. Compare fitting and scoring on disjoint pairs.

    Marginalize the original follow-up for a play-only change. For a joint
    change, choose the play after substituting the estimated child values.
    Break ties in favor of the original policy to avoid gratuitous changes.
    """

    def pick(x, p):
        keep = x >= x.max() - 1e-8
        weights = np.where(keep, p, 0.0)
        return weights / weights.sum() if weights.sum() else keep / keep.sum()

    halves = t["q"].reshape(2, 2, -1).mean(1)
    p = t["p"]
    fixed = halves.copy()
    child = {}
    for a, row in t["children"].items():
        x = row["q"].reshape(2, 2, -1).mean(1)
        fixed[:, a] = x @ row["p"]
        child[a] = x, row["p"]
    out = defaultdict(float)
    for i in range(2):
        tuned = fixed.copy()
        for a, (x, r) in child.items():
            tuned[:, a] = x @ pick(x[i], r)
        one = pick(fixed[i], p)
        both = pick(tuned[i], p)
        for key, k in (("fit", i), ("other", 1 - i)):
            ref = fixed[k] @ p
            play_only = fixed[k] @ one
            joint = tuned[k] @ both
            for name, gain in (
                ("play", play_only - ref),
                ("follow", tuned[k] @ p - ref),
                ("both", joint - ref),
                ("extra", joint - play_only),
            ):
                out[f"{key}/{name}"] += 0.5 * float(gain)
    return dict(out)


def aggregate(samples):
    # A start with many children still gets one vote.
    openings = defaultdict(list)
    for s, v in samples:
        openings[s].append(v)
    keys = sorted(samples[0][1])
    return {
        "menus": len(samples),
        "openings": len(openings),
        "stats": {
            k: paired([np.mean([d[k] for d in group]) for group in openings.values()])
            for k in keys
        },
    }


def report(data, scale):
    temp = defaultdict(list)
    for t in train.walk(data):
        hero = t["hero"]
        tag = t["tag"]
        s = t["opening"]
        info = tree(t, scale)
        temp[hero, tag].append((s, info))
        if tag == "combat" and t["children"]:
            temp[hero, "nested"].append((s, info))
            temp[hero, "rerank"].append((s, alternatives(t)))
        if tag == "draft":
            d = t["dist"]
            item = conflict(
                t["case"][2].eq(17).numpy(),
                d["guard"],
                d["chain"],
                d["guard0"],
                d["chain0"],
                t["q"].mean(0),
            )
            if item:
                temp[hero, "active"].append((s, item))
    return {
        h: {
            k: aggregate(temp[h, k])
            for k in ("draft", "active", "combat", "nested", "child", "rerank")
        }
        for h in HEROES
    }


def coverage(index):
    """Post-fit audit, counting each distinct card once per sampled menu.

    The same opening can contain both a draft and a combat menu. Their
    intersection is an upper bound on offer then use in the training set.
    """
    from g29_usage import name, vocab
    from g128_data import thaw

    ids = vocab()
    census = defaultdict(lambda: defaultdict(Counter))
    for job, sha in zip(train.bank.jobs(), index["hashes"], strict=True):
        part, h, _ = job
        p = train.bank.path(job)
        if digest(p) != sha:
            raise ValueError("changed census sample")
        group = census[f"{part}/{h}"]
        seen = defaultdict(dict)
        for tag, menu in train.bank.read(p)["menus"].items():
            raw = thaw(menu["row"])
            kinds = (1, 2) if tag == "combat" else (17,)
            options = raw["cat"][raw["cls_tok"], 17]
            for i, k in enumerate(raw["cls_kind"]):
                if k in kinds:
                    card = name(ids[options[i]][1])
                    seen[card][tag] = raw["index"]
                    if i == raw["a"]:
                        group[card][tag + "_taken"] += 1
        for card, at in seen.items():
            group[card].update(list(at))
            if "draft" in at and "combat" in at and at["combat"] > at["draft"]:
                group[card]["both_in_order"] += 1
    return census


def main():
    torch.set_num_threads(1)
    sealed = train.seal()
    completed = json.loads(train.bank.INDEX.read_text())
    if completed["hashes"][: len(sealed["hashes"])] != sealed["hashes"]:
        raise ValueError("changed training partition")
    trained = json.loads(train.OUT.read_text())
    if trained["inputs"] != train.origin():
        raise ValueError("source drift")
    nets = {
        k: read_net(play.folder(play.ARMS[k])).requires_grad_(False) for k in play.NAMES
    }
    data, errors = train.load("hold", nets["guard"])
    train.label(data, trained["scale"])
    predict(nets, data)
    doc = {
        "results": report(data, trained["scale"]),
        "coverage": coverage(completed),
        "errors": errors,
        "actors": {k: play.stamp(k) for k in play.NAMES},
        "source": {
            str(p): digest(Path(p))
            for p in (
                train.bank.INDEX,
                train.OUT,
                "g134_diagnostics.py",
                "g65_panel.py",
                "g120_fit.py",
                "g29_usage.py",
            )
        },
    }
    for h, m in doc["results"].items():
        print(
            h,
            m["nested"]["openings"],
            m["nested"]["stats"]["chain-guard/total"],
            m["child"]["stats"]["crossfit"],
        )
    Path("results/graph134-diagnostics.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
