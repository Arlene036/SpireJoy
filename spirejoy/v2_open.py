"""Additional on-policy training with lighter teacher influence over card rewards."""

import random

import torch

from v2_env import ROLES, ROOT, load
from v2_taste import fit
from v2_train import TRAIN, generate, ppo, restore, save

if __name__ == "__main__":
    torch.set_num_threads(1)
    random.seed(1119)
    torch.manual_seed(1119)
    if not (ROOT / "open.pt").exists():
        m = restore("p4")
        m.open_draft = True
        save(m, "open")
    cases = [(c, s) for s in TRAIN[72:96] for c in ROLES]
    m = restore("open")
    generate(m, "open", cases, True, 6)
    m = ppo(m, [load(ROOT / f"train_open/{c}-{s}.gz") for c, s in cases])
    save(m, "open1")
    fit("open1", "blend")
