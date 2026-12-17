"""Local offline reviews with full deck lists. No inputs to policy learning."""

import argparse
import json
from pathlib import Path

import horizon_choices
import horizon_review
from delta_collect import DEV, ROOT, actors
from delta_fit import LABELS as ARMS
from delta_trial import POLICIES, verify, weights
from duet_play import main
from horizon_play import run as replay

LABELS = {
    "rules": "Delta",
    "binary": "纯胜负",
    "instinct": "原版 Instinct",
    "joint": "仅联合 PPO",
    "parent": "训练起点",
}


def run(folder, role, opening, *, full=False, allowed=ARMS):
    from delta_data import returns

    out = replay(folder, role, opening, full=full, allowed=allowed)
    if not full:
        out["terminal_reward"] = float(
            returns(
                [out["won"], out["fixed_score"], out["finale_score"]],
                out["policy"] == "binary",
            )
        )
    return out


def files():
    return {
        k: (
            actors()[-1]
            if k == "parent"
            else weights("delta" if k == "rules" else k)[-1]
        )
        for k in LABELS
    }


def choices():
    horizon_choices.generate(root=ROOT, policies=files, labels=LABELS)


def review(
    *,
    root=ROOT,
    seeds=DEV,
    policies=POLICIES,
    checker=verify,
    names=LABELS,
    main_key="delta",
):
    from delta_report import follow_through

    def game(g, role):
        row = horizon_review.story(g, role)
        if g["won"]:
            row["follow"] = [
                round(follow_through(b) * 100, 1) for b in g["bosses"].values()
            ]
        return row

    template = Path("horizon_review.html").read_text()
    line = next(s for s in template.splitlines() if s.startswith("const labels="))
    labels = {
        (main_key if k == "rules" else k): v for k, v in names.items() if k != "parent"
    }
    if set(labels) != set(policies):
        raise ValueError("policy label mismatch")
    template = template.replace(
        line, "const labels=" + json.dumps(labels, ensure_ascii=False)
    )
    template = template.replace("HORIZON", main_key.upper()).replace(
        "'horizon'", repr(main_key)
    )
    template = template.replace("旧版对照没有逐战数据。", "")
    template = template.replace(
        " if(g.prior){",
        """ if(g.follow){
  add(p,'p','每回合首张出伤牌之后，后续手动出牌占两场首领总伤害的比例分别为 '+g.follow.join('% 和 ')+'%。')
 }
 if(g.prior){""",
    )
    horizon_review.generate(
        root=root,
        seeds=seeds,
        policies=policies,
        verify=checker,
        describe_game=game,
        template=template,
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, ROOT / "delta")
    else:
        p = argparse.ArgumentParser()
        p.add_argument("view", choices=("review", "choices"))
        {"review": review, "choices": choices}[p.parse_args().view]()
