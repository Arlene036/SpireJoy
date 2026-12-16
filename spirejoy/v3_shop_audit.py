"""Post-hoc one-step shop alternatives. Kept strictly outside training folders."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from v2_blind import entity
from v2_env import load, store
from v2_signal import opt
from v3_ablation import restore_distilled
from v3_confirm import CAND
from v3_data import D
from v3_discard import discard_report, menus
from v3_replay import audit


def compare_shop():
    original = load(CAND / "Silent-25935205.gz")
    c = original["role"]
    s = original["seed"]
    j = next(
        n
        for n, p in enumerate(original["path"])
        if p["type"] == 14 and p["floor"] == 18 and p["gold"] == 141
    )
    ref = original["path"][j]

    def one(index):
        agent = restore_distilled("upside")
        policy = agent.draft

        def fork(role, p, hist, past):
            a = policy(role, p, hist, past)
            if len(past) != j:
                return a
            assert hist == original["trace"][: ref["seen"]] and a == ref["selected"]
            assert p["tokens"] == ref["tokens"] and p["actions"] == ref["actions"]
            return index

        agent.draft = fork
        folder = D / "shop-audit-upside" / str(index)
        f = folder / f"{c}-{s}.gz"
        if not f.exists():
            store(f, agent.run(c, s))
        d = load(f)
        assert d["stamp"] == original["stamp"] and d["path"][j]["selected"] == index
        if index == ref["selected"]:
            assert d["trace"] == original["trace"] and d["deck"] == original["deck"]
        data = discard_report(d["trace"], list(menus(d)))
        late = [x for row in data if row["floor"] >= 18 for x in row["menus"]]
        return {
            "action": entity(opt(ref, index)) if ref["kinds"][index] != 28 else "离店",
            "original": index == ref["selected"],
            "floor": d["floor"],
            "outcome": d["outcome"],
            "menus": len(late),
            "eligible": sum(bool(x["eligible_granted"]) for x in late),
            "used": sum(x["selected_granted"] for x in late),
            "auto": audit(folder, [s])["observed_auto_events"],
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(one, range(len(ref["actions"]))))
    Path("results/shop-audit.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare_shop()
