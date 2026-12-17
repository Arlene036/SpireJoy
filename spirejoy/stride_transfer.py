"""Check forecasting against paired simulations in each held-out opening."""

import json
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from stride_collect import ROOT, TRAIN, verify_panel
from stride_coverage import names, occurrences
from stride_data import FIT, HOLD, dataset
from stride_events import AXES, N_TARGETS, windows
from stride_fit import LABELS, validate
from stride_forecast import transfer
from stride_probe import before_attention, paired_error
from switch_fit import restore
from switch_review import display_menu
from v9_collect import ROLES, read


def page(rows):
    data = json.dumps(rows, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return (
        Path("stride_transfer.html")
        .read_text()
        .replace("__ROWS__", data.replace("<", r"\u003c"))
    )


def accuracy(rows, tag):
    values = []
    for row in rows:
        target = np.array(row["target"])
        prediction = np.array(row["pred"][tag])
        n = len(target)
        for left in range(n):
            for right in range(left + 1, n):
                values.append(
                    (target[left] - target[right], prediction[left] - prediction[right])
                )
    a, b = np.moveaxis(np.asarray(values), 1, 0)
    result = {}
    for j, k in enumerate(AXES[:N_TARGETS]):
        scoped = np.abs(a[:, j]) > 1.0e-8
        correct = a[:, j] * b[:, j] > 0
        result[k] = {
            "correct": int((scoped & correct).sum()),
            "different": int(scoped.sum()),
            "pairs": len(scoped),
        }
    return result


def panels(test):
    from v8_model import N

    vocab = load_vocab()
    records = {}
    by_key = {(s, k, r["index"]): (a, r, y) for s, k, a, r, y in test}
    for k in ROLES:
        for s in HOLD:
            main, *children = read(ROOT / "train" / f"{k}-{s}.gz")
            floors = {i: f for a, f, o, c, i in main["picks"]}
            offers = {i: names(vocab, o) for _, _, o, _, i in main["picks"]}
            for i, t in windows(children, 2):
                key = s, k, i
                if key not in by_key:
                    continue
                act, row, y = by_key[key]
                deck, relics, opts = display_menu(row, N.C)
                if len(opts) != len(y):
                    raise ValueError("wrong offer count")
                raw = t.mean(2)
                records[key] = {
                    "role": k,
                    "opening": s,
                    "floor": floors[i],
                    "act": act,
                    "cards": list(deck.items()),
                    "relics": relics,
                    "options": opts,
                    "events": [
                        occurrences(
                            [
                                g
                                for g in children
                                if g["fork"][0] == i and g["fork"][3] == j
                            ],
                            t.shape[2],
                            offers[i][j],
                        )
                        if j in offers[i]
                        else None
                        for j in range(len(opts))
                    ],
                    "target": y.tolist(),
                    "streams": raw.tolist(),
                    "length": t.shape[2],
                    "pred": {},
                    "prob": {},
                }
    if set(records) != set(by_key):
        raise ValueError("missing held-out rows")
    return records


def predict(model, tag, train, test, records):
    import torch

    from v8_model import pack

    def save(item, est):
        s, k, _, r, _ = item
        records[s, k, r["index"]]["pred"][tag] = est.tolist()

    checks = transfer(model, train, test, observe=save)
    with torch.no_grad():
        for j in range(0, len(test), 24):
            part = test[j : j + 24]
            z = model(pack([p[3] for p in part]), False)[0].softmax(1)
            for (s, k, _, r, _), p in zip(part, z, strict=True):
                v = p[: r["n_classes"]]
                if not torch.isclose(v.sum(), v.new_tensor(1.0)):
                    raise ValueError("masked legal option")
                records[s, k, r["index"]]["prob"][tag] = v.tolist()
    return checks


def run():
    import torch

    torch.set_num_threads(2)
    verify_panel(ROOT / "train", TRAIN)
    _, train, info = dataset(FIT)
    _, test, hold = dataset(HOLD)
    records = panels(test)
    check = {}
    ids = {}
    for tag in ("parent", *LABELS):
        model, _ = restore()
        if tag != "parent":
            m = validate(tag)
            if info != m["training"]:
                raise ValueError("incorrect probe fitting data")
            ids[tag] = m["checkpoint"]
            state = torch.load(
                ROOT / tag / "joint.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(state["model"])
        check[tag] = predict(model.eval(), tag, train, test, records)
        if tag == "stride":
            check["input"] = before_attention(model, train, test, records)
    report = {
        "weights": ids,
        "training": info,
        "held": hold,
        "scores": check,
        "roles": {},
    }
    for k in ROLES:
        xs = [v for v in records.values() if v["role"] == k]
        a = np.array([np.argmax(v["prob"]["stride"]) for v in xs])
        b = np.array([np.argmax(v["prob"]["joint"]) for v in xs])
        report["roles"][k] = {
            "n": len(xs),
            "flips": int((a != b).sum()),
            "paired_error": {t: paired_error(xs, t) for t in ("joint", "input")},
            "order": {t: accuracy(xs, t) for t in check},
        }
    (ROOT / "transfer.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "transfer.html").write_text(page(list(records.values())))
    print("held-out menus", len(records), "openings", len(HOLD) * len(ROLES))


if __name__ == "__main__":
    run()
