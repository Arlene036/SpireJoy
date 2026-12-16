"""Post-hoc diagnostic. Change one reward choice and release the policy again."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import torch

from v2_blind import entity
from v2_env import load, store
from v2_signal import opt
from v3_ablation import restore_distilled
from v3_confirm import CAND
from v3_data import D
from v3_replay import audit


def diagnose(seed, floor):
    base = load(CAND / f"Silent-{seed}.gz")
    j = next(
        i for i, p in enumerate(base["path"]) if p["type"] == 10 and p["floor"] == floor
    )
    screen = base["path"][j]

    def fork(b):
        agent = restore_distilled()
        draft = agent.draft

        def intervene(c, p, h, path):
            a = draft(c, p, h, path)
            if len(path) == j:
                assert (
                    p["tokens"] == screen["tokens"]
                    and p["actions"] == screen["actions"]
                    and h == base["trace"][: screen["seen"]]
                    and a == screen["selected"]
                )
                return b
            return a

        agent.draft = intervene
        folder = D / f"diagnostic/{seed}-{floor}/{b}"
        d = agent.run("Silent", seed)
        assert d["path"][j]["selected"] == b
        if b == screen["selected"]:
            assert d["trace"] == base["trace"] and d["outcome"] == base["outcome"]
        store(folder / f"Silent-{seed}.gz", d)
        evidence = audit(folder, [seed])
        return {
            "option": entity(opt(screen, b)) if screen["kinds"][b] == 17 else "跳过",
            "original": b == screen["selected"],
            "floor": d["floor"],
            "outcome": d["outcome"],
            "events": evidence["observed_auto_events"],
            "basic": evidence["basic_defend_events"],
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fork, range(len(screen["actions"]))))
    print(rows)
    (D / f"diagnostic/{seed}-{floor}/result.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    diagnose(*map(int, sys.argv[1:]))
