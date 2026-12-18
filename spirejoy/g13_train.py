"""Run all five fits from one immutable table of sampled trajectories."""

from g9_collect import HIGH, write
from g9_data import expand
from g10_edges import training
from g12_data import data12
from g13_fit import fit, network
from g13_matched import KEY, PLAN, manifest, matched


def main():
    import torch

    torch.set_num_threads(4)
    write(PLAN, manifest())
    net = network(HIGH)[0]
    data = expand(net)
    training(net, data)
    natural = data12(data)
    for key in ("paired", "amp", "binary", "heavy"):
        fit(key, natural)
    with matched():
        fit(KEY, natural)


if __name__ == "__main__":
    main()
