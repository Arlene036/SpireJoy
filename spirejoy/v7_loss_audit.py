"""Read-only diagnostics for the published V7. No optimizer, training or checkpoint writes."""

import json
from collections import Counter, defaultdict
from statistics import mean, median

import torch

from metrics import measure
from v2_env import ROLES, load
from v4_audit import options
from v4_data import TEST
from v4_explore import validate
from v4_signal import summarize
from v4_train import fingerprint, sample
from v5_late import eligible
from v6_eval import ROOT as PREVIOUS
from v6_train import OUTPUT, build
from v7_eval import ROOT, read, setup
from v7_history import CACHE
from v7_objective import loss_terms, rollout_targets, targets
from v7_train import OUT, datasets, restore


def mean_values(rows):
    return {k: mean(x[k] for x in rows) for k in rows[0]}


def labels(model, stamps, sim):
    """Recompute losses from training and held-out branches separately."""
    summary = defaultdict(list)
    outcomes = defaultdict(Counter)
    for c, held, j, groups in datasets(stamps["v6r"], sim, [], defaultdict(Counter)):
        split = "held" if held else "train"
        d = groups[0][0]
        p = d["path"][j]
        seen = p["seen"]
        y = []
        for group in groups:
            values = []
            for e in group:
                suffix = {
                    "trace": e["trace"][seen:],
                    "events": e["events"][seen:],
                    "outcome": e["outcome"],
                    "deck": (),
                }
                s = summarize(suffix)
                values.append(rollout_targets(s))
                ct = outcomes[split]
                ct["arms"] += 1
                ct["no_fights"] += not s["fights"]
                ct["fights_without_end_turn"] += bool(s["fights"]) and not any(
                    r[8] >= 2
                    and r[1] in ("elite", "boss")
                    and r[2] <= 6
                    and r[6] == "end_turn"
                    for r in suffix["trace"]
                )
                ct["repeat_capped"] += s["repeat"] >= 0.25
                ct["zero_repeat"] += s["repeat"] == 0
                ct["zero_utility"] += not s["win"]
            y.append(values)
        y = torch.tensor(y, dtype=torch.float32).mean(0)
        _, _, _, _, _, _own, gain, pred = model.parts(sample(d, j))
        terms = loss_terms(pred, gain, y)
        q = y[:, 3]
        outcomes[split]["tied_menus"] += bool(q.min() == q.max())
        outcomes[split]["menus"] += 1
        outcomes[split]["act3"] += int(p["act"] == 3)
        summary[split].append({k: float(v) for k, v in terms.items()})
    return {
        key: {"counts": outcomes[key], "weighted_loss": mean_values(rows)}
        for key, rows in summary.items()
    }


def snapshots():
    meta = json.loads((OUTPUT / "training.json").read_text())
    models = []
    for k in [b["producer"] for b in meta["ppo"]] + [meta["fingerprint"]]:
        m = build("standard")
        m.load_state_dict(torch.load(CACHE / f"{k}.pt", weights_only=True))
        if fingerprint(m) != k:
            raise ValueError("Wrong PPO snapshot")
        models.append(m.eval())
    return models


def skip_replay(c, policy, unit, history, stamps, sim):
    """Same menus throughout. Count only choices where skipping is legal."""
    counts = defaultdict(Counter)
    spans = defaultdict(list)
    for s in TEST[:96]:
        d = read("instinct", c, s, stamps, sim)
        for j, p in enumerate(d["path"]):
            if (
                p["type"] != 10
                or set(p["kinds"]) != {17, 18}
                or p["kinds"].count(18) != 1
            ):
                continue
            item = sample(d, j)
            a = p["kinds"].index(18)
            score, _, _, prior, _, own, gain, _ = policy.parts(item)
            choices = {
                f"ppo_{i}": int(m(item)[0].argmax()) for i, m in enumerate(history)
            }
            choices.update(
                instinct=p["selected"],
                scaled=int(own.argmax()),
                v7i=int((own + gain).argmax()),
                v7=int(score.argmax()),
                unit=int(unit(item)[0].argmax()),
            )
            for key, z in (("draft", own), ("gain", gain), ("prior", prior)):
                spans[key].append(float(z.max() - z.min()))
            for group in ("all", f"act{p['act']}"):
                ct = counts[group]
                ct["menus"] += 1
                for key, action in choices.items():
                    ct[key] += action == a
                ct["changed_by_gain"] += choices["scaled"] != choices["v7i"]
                ct["gained_skip"] += choices["scaled"] != a and choices["v7i"] == a
                ct["lost_skip"] += choices["scaled"] == a and choices["v7i"] != a
                ct["gain_favors_skip"] += int(gain.argmax()) == a
                ct["gain_skip_overruled"] += (
                    int(gain.argmax()) == a and choices["v7i"] != a
                )
    return {"skips": counts, "median_range": {k: median(v) for k, v in spans.items()}}


def late_returns(c, model, stamps, sim):
    """Compare the actual V7 proxy with the separate binary metric in all-win menus."""
    ct = Counter()
    contrast = []
    example = None
    for s in TEST[:96]:
        src = read("v6r", c, s, stamps, sim)
        j = next((i for i, p in enumerate(src["path"]) if eligible(p)), None)
        if j is None:
            continue
        d = load(PREVIOUS / "late" / stamps["v6r"] / f"{c}-{s}.gz")
        if (d["role"], d["seed"], d["agent"], d["policy"]) != (
            c,
            s,
            sim,
            stamps["v6r"],
        ) or d["trace"] != src["trace"]:
            raise ValueError("Wrong late fork")
        arms = validate(dict(d, producer=d["policy"]), d["policy"], j)
        if any(e["outcome"] != "won" for e in arms):
            continue
        arms = sorted(arms, key=lambda e: e["path"][j]["selected"])
        p = d["path"][j]
        skip = p["kinds"].index(18)
        start = p["seen"]
        returns = [targets(e, start)[-1] for e in arms]
        high = [measure(dict(e, char=c, trace=e["trace"][start:]))["fun"] for e in arms]
        scores, _, _, _, _, own, gain, _ = model.parts(sample(d, j))
        a = int(scores.argmax())
        if (
            example is None
            and int(gain.argmax()) == skip
            and a != skip
            and returns[a] < returns[skip]
        ):
            example = {
                "floor": p["floor"],
                "size": len(p["deck"]),
                "index": TEST.index(s),
                "options": options(p),
                "draft": own.tolist(),
                "gain": gain.tolist(),
                "scores": scores.tolist(),
                "utility": returns,
                "highlight": high,
            }
        ct["all_win"] += 1
        ct["same_highlight"] += len(set(high)) == 1
        ct["same_return"] += len(set(returns)) == 1
        ct["skip_strict_best"] += returns[skip] > max(
            v for i, v in enumerate(returns) if i != skip
        )
        ct["skip_best_ties_included"] += returns[skip] == max(returns)
        if a == skip:
            continue
        diff = returns[a] - returns[skip]
        contrast.append(diff)
        ct["took"] += 1
        ct["skip_higher"] += diff < 0
        ct["take_higher"] += diff > 0
        ct["same"] += diff == 0
        ct["binary_disagrees_strictly"] += (int(high[a]) - int(high[skip])) * diff < 0
    return {
        **ct,
        "mean_taken_minus_skip": mean(contrast) if contrast else None,
        "illustration": example,
    }


@torch.inference_mode()
def main():
    models, stamps, sim = setup()
    unit = restore("v7i-l2")
    meta = json.loads((OUT / "training.json").read_text())
    if meta["fingerprint"] != stamps["v7"] or meta["source"] != stamps["v6r"]:
        raise ValueError("Mismatched training records")
    result = {
        "policy": stamps["v7"],
        "unit": fingerprint(unit),
        "agent": sim,
        "labels": labels(models["v7"], stamps, sim),
    }
    print(result, flush=True)
    history = snapshots()
    for c in ROLES:
        result[c] = skip_replay(c, models["v7"], unit, history, stamps, sim)
        result[c]["late"] = late_returns(c, models["v7i"], stamps, sim)
        print(c, result[c], flush=True)
    (ROOT / "loss-audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
