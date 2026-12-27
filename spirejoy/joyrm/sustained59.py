"""Post-run scalarization for the sustain ablation. The reported J remains unscaled."""


def score(result):
    # The learner multiplies this by 0.5, adding 0.5 for a complete victory.
    exposure = min(1.0, result["cleared"] / 16)
    progress = 0.5 * exposure + 0.25 * result["acts"]
    return result["joy"] * (0.25 + 0.75 * exposure) + 0.60 * progress


def transform(data):
    def adjusted(r):
        return dict(r, joy=score(r))

    return [
        (
            adjusted(r),
            [
                dict(a, branches=[adjusted(x) for x in a["branches"]])
                if "branches" in a
                else a
                for a in rows
            ],
        )
        for r, rows in data
    ]
