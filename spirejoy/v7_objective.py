"""The entire V7 reward and loss. No report labels, card names or human data.

One simulator continuation produces (W, E, C, U). Average those four numbers
over continuations of the SAME action before passing the table to objective.
"""

from torch.nn import functional as F

from v4_signal import summarize


def rollout_targets(s):
    """Frozen V7 definition. Preserve the original hand-use fallback for replay."""
    hand_use = 1 - s["dead"] if s["fights"] else 0.0
    engine = 0.40 * s["chain"] + 0.35 * min(1.0, 4 * s["repeat"]) + 0.25 * hand_use
    ceiling = 0.55 * s["peak"] + 0.45 * s["pace"]
    utility = s["win"] * (0.16 + 0.84 * (0.5 * engine + 0.5 * ceiling) ** 3)
    return s["win"], engine, ceiling, utility


def targets(d, seen):
    """Use post-fork observations only. Ignore legacy quality and value fields."""
    stats = summarize(
        {
            "trace": d["trace"][seen:],
            "events": d["events"][seen:],
            "outcome": d["outcome"],
            "deck": (),
        }
    )
    return rollout_targets(stats)


def center(t):
    return t - t.mean(-1, keepdim=True)


def loss_terms(pred, gain, y):
    """Weighted terms, in optimizer order. Inputs have shapes [B,A,3], [B,A], [B,A,4]."""
    q = y[..., 3]
    diff = q.unsqueeze(-1) - q.unsqueeze(-2)
    margin = gain.unsqueeze(-1) - gain.unsqueeze(-2)
    # The denominator includes all A² ordered pairs, even ties and diagonal entries.
    pair = (F.softplus(-margin) * diff.clamp_min(0)).mean()
    return {
        "forecasts": F.mse_loss(pred, y[..., :3]),
        "advantage": F.mse_loss(gain, center(q)),
        "ranking": 0.5 * pair,
        "shrinkage": 0.08 * gain.square().mean(),
    }


def objective(pred, gain, y):
    """Train the gain G, not the deployed sum D + G (+ reference)."""
    return sum(loss_terms(pred, gain, y).values())
