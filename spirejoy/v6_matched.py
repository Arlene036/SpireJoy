"""Score the very same Instinct reward menus with and without its frozen prior.

No reward choices are executed here. Selection by card name is for analysis only.
"""

import json
from collections import Counter, defaultdict

import torch

from v2_env import ROLES
from v2_train import digest
from v4_audit import options
from v4_data import TEST, D
from v4_train import AGENT, fingerprint, sample
from v5_audit import WATCH, supply
from v6_eval import ROOT, policies, read


def analyze(item, models, p, card_labels, counts):
    outputs = {k: m(item) for k, m in models.items()}
    best = {k: int(res[0].argmax()) for k, res in outputs.items()}
    best["instinct"] = p["selected"]
    if int(outputs["v5"][3].argmax()) != best["instinct"]:
        raise ValueError("Control disagrees with the raw reference")
    prior = outputs["v5"][3]
    torch.testing.assert_close(
        outputs["v6_on"][0], outputs["v6"][0] + prior, atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        outputs["v5"][0], outputs["v5_off"][0] + prior, atol=1e-6, rtol=1e-5
    )
    labels = options(p)
    for card in card_labels:
        ix = [a for a, k in enumerate(labels) if k == card]
        for group in (
            ["all", "discard_ge10" if supply(p)[1] >= 0.10 else "discard_lt10"]
            if card == "MASTER_PLANNER"
            else ["all"]
        ):
            row = counts[card][group]
            row["offers"] += 1
            for name, i in best.items():
                row[name] += int(i in ix)
            for name, other in [("v5_off", "v5"), ("v6", "v6r"), ("v6", "v6_on")]:
                row[name + "_lost_to_" + other] += int(
                    best[name] in ix and best[other] not in ix
                )


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    models = policies(True)
    stamps = {
        "instinct": json.loads((D / "training.json").read_text())["fingerprint"],
        **{k: fingerprint(m) for k, m in models.items()},
    }
    sim = digest(AGENT)
    report = {"models": stamps, "agent": sim, "per_role": len(TEST)}
    for c in ROLES:
        counts = defaultdict(lambda: defaultdict(Counter))
        for s in TEST:
            d = read("instinct", c, s, stamps, sim)
            for j, p in enumerate(d["path"]):
                if p["type"] != 10:
                    continue
                selected = set(WATCH[c]).intersection(options(p))
                if selected:
                    analyze(sample(d, j), models, p, selected, counts)
        report[c] = dict(sorted(counts.items()))
        print(c, report[c], flush=True)
    (ROOT / f"matched-{len(TEST)}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
