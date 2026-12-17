"""One controlled change to the optimizer, independent of any card or action."""

import torch


@torch.no_grad()
def clear_first_moment(head, optimizer):
    """Zero only inherited Build actor momentum once, before the first step."""
    params = list(head.parameters())
    states = [optimizer.state.get(p, {}) for p in params]
    if not states or any(
        "exp_avg" not in state
        or "exp_avg_sq" not in state
        or int(state.get("step", 0)) <= 0
        or state["exp_avg"].shape != p.shape
        or not torch.isfinite(state["exp_avg"]).all()
        for p, state in zip(params, states, strict=True)
    ):
        raise ValueError("missing or invalid inherited Adam state")
    size = sum(float(state["exp_avg"].double().square().sum()) for state in states)
    if size <= 0:
        raise ValueError("no inherited momentum")
    for state in states:
        state["exp_avg"].zero_()
    return {"head_tensors": len(states), "norm_before": size**0.5}
