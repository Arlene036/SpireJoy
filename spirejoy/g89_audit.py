"""Separate changes in card order, gate mass and actually moving toward returns."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_screen import execute
from g56_policy import offset
from g57_validate import check
from g69_policy import policy
from g73_probe import summarize
from g81_gate import predict
from g83_train import SAVES, read_net
from g84_rank import observations
from g84_transfer import contrast
from g87_audit import transfer_pair
from g88_ablate import zero_head
from g88_fights import PANEL
from g88_fights import ROOT as FIGHTS
from g88_play import stamp as prior_stamp
from g89_panel import COUNT, ROOT, START
from g89_picks import PAIRS
from g89_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest
from v9_data import decode

PANEL_FILE = Path("results/graph89-panel.json")


def panel(h):
    meta = json.loads(PANEL_FILE.read_text())
    if meta["source"]["actor"] != stamp("dense") or meta["source"]["code"] != digest(
        Path("g89_panel.py")
    ):
        raise ValueError("different continuation policy")
    data = []
    for s in range(START, START + COUNT):
        p = ROOT / f"{h}-{s}.json"
        r = json.loads(p.read_text())
        if r["source"] != meta["source"] or (h, s) != (r["hero"], r["opening"]):
            raise ValueError("different policy or menu")
        if r["status"] != "ok":
            continue
        snap = p.with_suffix(".npz")
        if digest(snap) != r["snapshot"]:
            raise ValueError("different snapshot")
        with np.load(snap, allow_pickle=False) as z:
            row = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
        if not np.array_equal(row["cls_kind"] == 17, r["take"]) or not np.allclose(
            row["logits"], r["scores"], atol=1e-5
        ):
            raise ValueError("wrong hand")
        data.append((r, row))
    if len(data) != meta["heroes"][h]["n"]:
        raise ValueError("censored menus")
    return data


def actor(k):
    if k == "middle":
        from g88_audit import actor as old_actor

        return old_actor(k)
    a = ARMS[k.removesuffix("_raw")]
    n = read_net(folder(a))
    n.mode = a.mode
    n.edges.mul_(0 if k.endswith("_raw") else a.graph)
    return zero_head(n) if k == "search" else n


def sample(k, h, s, run=settings):
    with TemporaryDirectory() as temp:
        file = Path(temp) / "steps"
        cmd, env = run(k, h, s, False)
        if cmd[5] != "cal":
            raise ValueError("requires sampled policies")
        cmd[5:7] = ["trace-cal", file]
        g = json.loads(execute(cmd, env).stdout)
        combat = {b[0]: b[5] for b in g["probes51"]}
        draft = {b[0]: b[4] for b in g["kg"]}
        for row in decode(file):
            if row["n_classes"] < 2:
                continue
            idx = row["index"]
            if row["is_combat"]:
                edges = np.zeros((row["n_classes"], 10), np.float32)
                if k.endswith("net"):
                    if combat:
                        raise ValueError("unexpected combat search")
                else:
                    edges[:, 0] = offset(combat.pop(idx))
                row["edge"] = edges
                group = "combat"
            elif row["dtype"] == 10:
                row["edge"] = draft[idx]
                group = "draft"
            else:
                group = "other"
            yield group, row
        if combat:
            raise ValueError("unverified combat offsets")


def validate(k):
    n = actor(k)
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in range(219900000, 219900006):
            for tag, r in sample(k, h, s, run=settings):
                groups[tag].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            t: check(lambda b, e: policy(n, b, e, "split")[0], rs)
            for t, rs in groups.items()
        },
    }


def history(data):
    out = {}
    for k in KEYS:
        out[k] = {}
        for step in SAVES:
            n = read_net(home(k) / f"step{step}")
            n.edges.zero_()
            rows = []
            for (r, _), p in zip(data, predict(n, data), strict=True):
                cards = np.array(r["take"])
                q = p[cards] / p[cards].sum()
                y = np.asarray(r["returns"])[:, :, :2].mean(2)
                g = np.asarray(r["bias"])[cards]
                rows.append(
                    {
                        "graph_gap": float((q - 1 / len(q)) @ g)
                        if np.ptp(g) > 1e-6
                        else None,
                        "agrees": float(g[q.argmax()] == g.max())
                        if np.ptp(g) > 1e-6
                        else None,
                        "skip": float(p[~cards].sum()),
                        "conditional_gain": float(
                            (q - 1 / len(q)) @ y[:, cards].mean(0)
                        ),
                        "order": observations(y, p, cards)["cards"],
                    }
                )
            out[k][str(step)] = summarize(rows)
    return out


def analyze(data):
    pred = {k: predict(actor(k), data) for k in ARMS}
    shifts = {a + "-" + b: [] for a, b in PAIRS}
    for i, (row, r) in enumerate(data):
        cards = r["cls_kind"] == 17
        expected = torch.tensor(row["scores"], dtype=torch.float64).softmax(0).numpy()
        if not np.allclose(pred["dense"][i], expected, atol=5e-6, rtol=0):
            raise ValueError("fresh menu parity")
        v = np.asarray(row["returns"]).mean(0)
        y = np.stack([v[:, :2].mean(1), v[:, 1], v[:, 2], v[:, 0]], 1)
        for a, b in PAIRS:
            p, q = pred[a][i], pred[b][i]
            gap = contrast(p, q, cards, y)
            if (a, b) in (("full", "off"), ("boost", "full")) and abs(
                gap["skip"]
            ) > 2e-6:
                raise ValueError("graph affected skip")
            gap.update(
                has_graph=int(np.ptp(np.array(row["bias"])[cards]) > 1e-6),
                next_changed=int(np.ptp(y[:, 2]) > 0),
                boss=float((p - q) @ v[:, 5]),
                next_three=float((p - q) @ v[:, 4]),
            )
            shifts[a + "-" + b].append(gap)
    return {"n": len(data), "changes": {k: summarize(v) for k, v in shifts.items()}}


def battles(root):
    data = []
    for m in root["valid"]:
        p = FIGHTS / m["file"]
        if digest(p) != m["hash"]:
            raise ValueError("changed combat snapshot")
        with np.load(p, allow_pickle=False) as z:
            r = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
        y = r.pop("returns")
        if y.shape != (2, m["options"], 6) or not r["is_combat"]:
            raise ValueError("wrong combat hand")
        data.append((y, r))
    if not data:
        raise ValueError("no valid probes")
    # One choice only, subsequent search and play are Middle's for all models.
    keys = [*KEYS, "base", "middle"]
    pred = {k: predict(actor(k), data) for k in keys}
    raw = {
        k: predict(
            actor(k), [(y, dict(r, edge=np.zeros_like(r["edge"]))) for y, r in data]
        )
        for k in keys
    }
    signals = []
    shifts = {a + "-" + b: [] for a, b in PAIRS if a in keys and b in keys}
    for i, (trial, r) in enumerate(data):
        if not np.allclose(
            pred["middle"][i],
            torch.tensor(r["logits"]).softmax(0).numpy(),
            rtol=0,
            atol=5e-6,
        ):
            raise ValueError("reference changed")
        y = trial[:, :, 0].mean(0)
        row = {}
        for key in keys:
            p = pred[key][i]
            q = raw[key][i]
            row[key + "_raw"] = float(q @ y)
            row[key + "_plus_search"] = float((p - q) @ y)
            row[key + "_top_change"] = int(p.argmax() != q.argmax())
        offset = r["edge"][:, 0].astype(float)
        search = np.exp(offset - offset.max())
        search /= search.sum()
        row["tv_from_search_only"] = float(np.abs(pred["full"][i] - search).sum() / 2)
        row["search_only_minus_uniform"] = float(search @ y - y.mean())
        row["raw_minus_uniform"] = float(raw["full"][i] @ y - y.mean())
        row["full_minus_search_alone"] = float((pred["full"][i] - search) @ y)
        row["cross_stream_minus_full"] = transfer_pair(trial[:, :, 0]) - float(
            pred["full"][i] @ y
        )
        row["raw_gain"] = float((raw["full"][i] - raw["dense"][i]) @ y)
        row["all_sampled_lost"] = int(not y.any())
        row["sample_upper_gap"] = float(y.max() - pred["full"][i] @ y)
        signals.append(row)
        for a, b in PAIRS:
            if a not in keys or b not in keys:
                continue
            p, q = pred[a][i], pred[b][i]
            y = trial.mean(0)
            value = (p - q) @ y
            shifts[a + "-" + b].append(
                {
                    "changed": int(p.argmax() != q.argmax()),
                    "tv": float(abs(p - q).sum() / 2),
                    "fight": float(value[0]),
                    "joy": float(value[1]),
                    "win": float(value[-1]),
                    "live": int(np.ptp(y[:, 0]) > 0),
                    "greedy": float(y[p.argmax(), 0] - y[q.argmax(), 0]),
                    "clear_a": float(p @ y[:, 0]),
                    "clear_b": float(q @ y[:, 0]),
                }
            )
    return {
        "n": len(data),
        "probe": summarize(signals),
        "options": sum(len(r["logits"]) for _, r in data),
        "changes": {k: summarize(v) for k, v in shifts.items()},
    }


def main():
    torch.set_num_threads(1)
    ref = json.loads(PANEL.read_text())
    if ref["actor"] != prior_stamp("middle") or ref["code"] != digest(
        Path("g88_fights.py")
    ):
        raise ValueError("changed combat cohort")
    out = {
        "panel": digest(PANEL_FILE),
        "fights": digest(PANEL),
        "source": digest(Path(__file__)),
        "heroes": {},
        "parity": {k: validate(k) for k in ARMS},
    }
    for h in HEROES:
        data = panel(h)
        out["heroes"][h] = {
            "fresh": analyze(data),
            "history": history(data),
            "battles": {a: battles(root) for a, root in ref["heroes"][h].items()},
        }
    combined = [
        m for h in HEROES for g in ref["heroes"][h].values() for m in g["valid"]
    ]
    out["combined"] = battles({"valid": combined})
    Path("results/graph89-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
