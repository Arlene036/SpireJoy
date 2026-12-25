"""Counterfactual logit readout and action checks on common held-out menus."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import HEROES, STREAM, encode
from g26_model import Scratch, batch
from g27_graph import COEFS
from g31_eval import POLICIES, lock
from g31_rollout import ARMS, PRE, collect

CHECK = range(121020000, 121020128)


def sample(job):
    root, h, s = job
    _, rows, _ = collect(PRE, h, s, STREAM, root / f"{h}-{s}", False, True)
    return [r for r in rows if "edge" in r or "tactics" in r]


def combat(row, z):
    q = row["tactics"]
    clear = torch.tensor([float(x["clear"]) for x in q], dtype=torch.double)
    v = 0.45 * clear + 0.20 * torch.tensor([x["joy"] for x in q], dtype=torch.double)
    p = z.double().softmax(0)
    a = int(p.argmax())
    rescue = row["rescue"]
    return Counter(
        menus=1,
        extreme=int(float(p.max()) >= 0.995),
        possible=int(clear.max()),
        top_clear=int(clear[a]),
        expected_clear=float(p @ clear),
        top_q=float(v[a]),
        expected_q=float(p @ v),
        rescue=len(rescue) > 0,
        adopted=int(a in rescue),
        rescue_mass=float(p[rescue].sum()),
    )


def draft(z, direct, bonus, original):
    # Define conflict once with the parent policy and its graph.
    base = int(original.argmax())
    target = int((original + bonus).argmax())
    cur = int(direct.argmax())
    g = int((direct + bonus).argmax())
    p = z.double().softmax(0)
    out = Counter(
        menus=1,
        extreme=int(p.max() >= 0.995),
        switched=int(cur != g),
        signal=int(bonus.max() != bonus.min()),
        tv=float(
            0.5
            * ((direct.double() + bonus).softmax(0) - direct.double().softmax(0))
            .abs()
            .sum()
        ),
    )
    if base != target:
        out.update(
            conflict=1,
            learned_choice=int(cur == target),
            revert=int(cur == base),
            final_choice=int(z.argmax() == target),
            base_gap=float(direct[target] - direct[base]),
        )
    return out


@torch.no_grad()
def score(rows, nets):
    out = {k: {"combat": Counter(), "draft": Counter()} for k in nets}
    for tag in ("tactics", "edge"):
        part = sorted([r for r in rows if tag in r], key=lambda r: r["n_tok"])
        for i in range(0, len(part), 48):
            items = part[i : i + 48]
            b, e, z, m = batch(items)
            direct = {
                k: net(b, torch.zeros_like(e)).masked_fill(~m, -1e7)
                for k, net in nets.items()
            }
            bonus = e @ torch.tensor(COEFS["strong"])
            origin = direct["pre"]
            if (origin + bonus - z).abs().max() > 5e-4:
                raise ValueError("failed numerical replay")
            for k, net in nets.items():
                pred = direct[k] + e @ net.edges
                for j, r in enumerate(items):
                    n = r["n_classes"]
                    v = pred[j, :n]
                    if tag == "tactics":
                        out[k]["combat"].update(combat(r, v))
                    else:
                        out[k]["draft"].update(
                            draft(v, direct[k][j, :n], bonus[j, :n], origin[j, :n])
                        )
                        if k == "repeat":
                            other = direct["blind"][j, :n]
                            out[k]["draft"].update(
                                changed_raw=int(
                                    direct[k][j, :n].argmax() != other.argmax()
                                ),
                                changed_same_graph=int(
                                    v.argmax() != (other + bonus[j, :n]).argmax()
                                ),
                            )
    return out


def main():
    torch.set_num_threads(1)
    nets = {}
    for k in ("pre", *ARMS):
        net = Scratch()
        net.load_state_dict(
            torch.load(
                POLICIES[k] / "scratch.pt", map_location="cpu", weights_only=True
            )
        )
        nets[k] = net.eval()
    results = {"locks": {k: lock(k) for k in nets}}
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        for h in HEROES:
            jobs = [(Path(tmp), h, s) for s in CHECK]
            results[h] = score(
                [r for rows in pool.map(sample, jobs) for r in rows], nets
            )
            print(h, results[h]["repeat"], flush=True)
    Path("results/graph31-fixed.json").write_text(encode(results) + "\n")


if __name__ == "__main__":
    main()
