"""Terminal evidence for same-battle interventions. No policy or graph inputs."""

from joyrm.scratch27 import fight


def score(b, turn, start):
    """Compare only the remainder of this turn for local conversions.

    Combat completion and linked play are evaluated at the fight boundary.
    """
    if type(b.get("cleared")) is not bool or not 0 < start <= len(b["events"]):
        raise ValueError("unknown branch terminal or invalid prefix")
    hit = absorbed = 0
    for _, (t, _, _, e) in b["events"][start:]:
        if t != turn:
            continue
        if e[0] == "hit" and e[4]:
            hit += max(0, e[2] - max(e[3], 0))
        if e[0] == "incoming":
            absorbed += max(0, e[1])
    axes = fight(b)
    joy = (
        0.35 * axes["burst"]
        + 0.3 * axes["chain"]
        + 0.2 * axes["flow"]
        + 0.15 * axes["reuse"]
    )
    convert = min(1.0, (hit + absorbed) / 40)
    value = 0.45 * int(b["cleared"]) + 0.35 * convert + 0.20 * joy
    return {
        "value": value,
        "clear": int(b["cleared"]),
        "hit": hit,
        "absorbed": absorbed,
        "joy": joy,
    }


def panel(g):
    out = {}
    for idx, i, turn, start, action, options in g["combat_panel"]:
        fight = g["bosses"][str(i)]
        if idx in out or len(options) < 2:
            raise ValueError("degenerate state")
        if [x[0] for x in options] != list(range(len(options))):
            raise ValueError("misaligned combat actions")
        if options[action][1:] != [fight["cleared"], fight["events"][start:]]:
            raise ValueError("original combat changed on replay")
        out[idx] = (
            action,
            [
                score(
                    {
                        "events": fight["events"][:start] + suffix,
                        "boss": fight["boss"],
                        "cleared": win,
                    },
                    turn,
                    start,
                )
                for _, win, suffix in options
            ],
        )
    return out
