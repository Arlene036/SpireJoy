"""One width switch for the training sampler and evaluation, including forks."""


def widen(env):
    cfg = env["SPIRE_BLIND51"].split(",")
    if (
        cfg
        not in (
            ["3", "4", "30", "110", "130", "150", "35", "4"],
            ["0", "4", "30", "110", "130", "150", "35", "4"],
        )
        or env["SPIRE_EXTRA54"] != "65"
    ):
        raise ValueError("unexpected search configuration")
    if cfg[0] != "0":
        cfg[1] = "10"
        env["SPIRE_BLIND51"] = ",".join(cfg)
