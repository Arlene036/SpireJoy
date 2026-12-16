"""Local joint adapter serving and paired comparison against the V2 candidate."""

import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch

from panel import check
from v2_env import ROLES, ROOT, load, store
from v2_signal import V, opt
from v2_train import actor_for, digest, restore
from v3_data import DEV, TEST, D
from v3_joint import Joint, build, combat, plan
from v3_memory import choose, fit_memory


class Player:
    def __init__(self, epoch, scale, threshold, memory=False):
        self.parent = actor_for(restore("blend").eval())
        f = D / f"joint{epoch}.pt"
        net = torch.load(f, weights_only=True)
        assert net["parent"] == digest(ROOT / "blend.pt")
        self.model = Joint().eval()
        self.model.load_state_dict(net["state"])
        self.support = net["support"]
        self.memory = fit_memory(self.model) if memory else {}
        self.scale = scale
        self.threshold = threshold
        self.stamp = f"{digest(f)}-{scale}-{threshold}"

    @torch.no_grad()
    def draft(self, c, p, h, path):
        a = self.parent(c, p, h, path)
        p["parent"] = a
        if p["type"] not in (10, 16):
            return a
        state, x = build(c, p)
        pred = self.model(torch.tensor(state).expand(len(x), -1), torch.from_numpy(x))[
            :, 0
        ]
        p["delta"] = pred.tolist()
        return choose(
            self.model,
            self.memory,
            c,
            p,
            (torch.tensor(p["new"]) + self.scale * pred).numpy(),
        )

    @torch.no_grad()
    def fight(self, p, state):
        if state is None:
            return p["teacher"]
        # Leave the target ranking to the parent and never displace a top-ranked play of the same card.
        best = {}
        for i, k, gap in p["options"]:
            if k not in best or gap < best[k][1]:
                best[k] = (i, gap)
        x = np.stack([combat(p, k, gap) for k, (_, gap) in best.items()])
        scores = self.model(
            torch.tensor(state).expand(len(x), -1), torch.from_numpy(x)
        )[:, 1].tolist()
        p["scores"] = scores
        i = max(range(len(scores)), key=scores.__getitem__)
        return list(best.values())[i][0] if scores[i] > self.threshold else p["teacher"]

    def run(self, c, s):
        with subprocess.Popen(
            ["target/release/examples/build_agent", "--joint", ",".join(self.support)],
            stdin=-1,
            stdout=-1,
            text=True,
        ) as proc:

            def send(x):
                print(x, file=proc.stdin, flush=True)

            send(f"{c} {s} greedy")
            h = []
            path = []
            events = []
            state = None
            while True:
                p = json.loads(proc.stdout.readline())
                if "outcome" in p:
                    assert p["outcome"] in ("won", "lost") and h == p["trace"][: len(h)]
                    send("done")
                    send("quit")
                    return dict(
                        p, path=path, seed=s, role=c, combat=events, stamp=self.stamp
                    )
                if p.get("combat"):
                    a = self.fight(p, state)
                    events.append(dict(p, selected=a))
                else:
                    h.extend(p.pop("history"))
                    p["seen"] = len(h)
                    a = self.draft(c, p, h, path)
                    state = plan(c, p)
                    p["selected"] = a
                    path.append(p)
                send(a)


def calibration():
    for epoch in [20, 70]:
        player = Player(epoch, 0, 0)
        for role in ROLES:
            rows = []
            for s in DEV:
                d = load(ROOT / f"test_blend/{role}-{s}.gz")
                for p in d["path"]:
                    if p["type"] not in (10, 16):
                        continue
                    state, x = build(role, p)
                    pred = (
                        player.model(
                            torch.tensor(state).expand(len(x), -1), torch.from_numpy(x)
                        )[:, 0]
                        .detach()
                        .numpy()
                    )
                    rows.append((p, pred))
            for scale in [0.25, 0.50, 0.80, 1.2]:
                cnt = Counter()
                for p, z in rows:
                    a = int(np.argmax(np.asarray(p["new"]) + scale * z))
                    cnt["total"] += 1
                    cnt["diff"] += int(a != p["selected"])
                    for i, k in enumerate(p["kinds"]):
                        if k == 17:
                            key = V[opt(p, i)][1]
                            if key in player.support:
                                cnt[key] += 1
                                cnt[key + "_pick"] += int(i == a)
                    if p["type"] == 10:
                        cnt["skip"] += int(p["kinds"][a] == 18)
                        cnt["oldskip"] += int(p["kinds"][p["selected"]] == 18)
                print(role, epoch, scale, dict(cnt))


def evaluate(tag, epoch, scale, threshold, phase):
    player = Player(epoch, scale, threshold, memory=tag in ("routes", "credit"))
    seeds = DEV if phase == "dev" else TEST
    folder = D / tag / phase

    def one(c, s):
        f = folder / f"{c}-{s}.gz"
        if not f.exists():
            store(f, player.run(c, s))
        d = load(f)
        assert (d["role"], d["seed"], d["stamp"]) == (c, s, player.stamp)
        return (
            c,
            s,
            d["outcome"],
            sum(p["selected"] != p["parent"] for p in d["path"]),
            sum(p["selected"] != p["teacher"] for p in d["combat"]),
        )

    with ThreadPoolExecutor(max_workers=7) as pool:
        todo = [pool.submit(one, c, s) for s in seeds for c in ROLES]
        for j, f in enumerate(as_completed(todo), 1):
            print(j, len(todo), f.result(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
    if len(sys.argv) == 1:
        calibration()
    else:
        tag, epoch, scale, threshold, phase = sys.argv[1:]
        assert phase in ("dev", "test")
        evaluate(tag, int(epoch), float(scale), float(threshold), phase)
