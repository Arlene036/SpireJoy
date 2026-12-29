"""Run-time intervention: remove combat scores, keep the Full build model and search."""

import torch

from g83_train import read_net
from g88_play import BASE, WEIGHTS


def zero_head(net):
    with torch.no_grad():
        for param in net.base.head_combat.parameters():
            param.zero_()
    return net


if __name__ == "__main__":
    # The engine uses only the combat output from this separate file. Reuse a
    # verified scratch checkpoint so every output is zero for every legal move.
    zero_head(read_net(WEIGHTS)).export(BASE / "zero")
