"""Select the run-level curriculum and the independent combat comparison."""

ARMS = ("win", "flat", "delayed", "immediate")


def phase(arm, step):
    if arm not in ARMS or not 0 <= step < 80:
        raise ValueError("invalid schedule")
    if arm == "win":
        return "win"
    if arm == "flat" or step >= 64:
        return "joint"
    return "fight" if step < 32 else "boss"


def local(option, arm):
    if arm not in ARMS or arm == "win":
        raise ValueError("no combat comparison")
    value = 0.45 * option["clear"] + 0.20 * option["joy"]
    if arm == "immediate":
        value += 0.35 * min(1.0, (option["hit"] + option["absorbed"]) / 40)
        if abs(value - option["value"]) > 1e-7:
            raise ValueError("conversion mismatch")
    return value
