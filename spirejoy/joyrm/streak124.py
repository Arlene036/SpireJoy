"""Offline alternative. Pay the strongest contiguous window per act without forgetting it."""

from collections import deque


def paths(rows):
    windows = {a: deque(maxlen=4) for a in (1, 2, 3)}
    best = {a: 0.0 for a in windows}
    prior = 1
    for act, clear, value in rows:
        if (
            act not in windows
            or act < prior
            or type(clear) is not bool
            or not 0 <= value <= 1
        ):
            raise ValueError("invalid sequence")
        prior = act
        w = windows[act]
        w.append(value if clear else 0.0)
        best[act] = max(best[act], sum(w))
        yield sum(best.values()) / 12
