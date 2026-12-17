"""Exact masked PPO objective for the three affine readouts on fixed activations.

Work in a flat array of legal alternatives. The score of an illegal action is
never constructed. Condition on the temperature draw for each decision.
"""

import numpy as np

BUDGET = {"draft": 0.035, "build": 0.004, "combat": 0.001}
CLIP = 0.2
STEPS = 5


def expand(x, n):
    return np.repeat(x, n, axis=0)


class Route:
    def __init__(self, d):
        self.n = d["n"]
        self.start = np.r_[0, self.n.cumsum()[:-1]]
        self.chosen = self.start + d["action"]
        self.w = d["weight"]
        self.temp = d["temp"]
        if (
            not np.isclose(self.w.sum(), 1)
            or np.min(self.w) <= 0
            or np.min(self.temp) <= 0
            or not np.isfinite(d["x"]).all()
        ):
            raise ValueError("invalid batch")
        self.old = self.logprobs(d["logit"].astype(float))
        self.p = np.exp(self.old)
        self.adv = d["adv"]
        # Subtract a per-menu constant for accuracy. Common bias cancels.
        self.x = d["x"]
        self.x /= expand(self.temp, self.n).astype(np.float32)[:, None]
        # Avoid another copy of all activations for weighted centering.
        gram = np.zeros((self.x.shape[1],) * 2)
        for j in range(0, len(self.n), 2048):
            stop = min(j + 2048, len(self.n))
            a = self.start[j]
            end = self.start[stop] if stop < len(self.n) else len(self.x)
            idx = slice(a, end)
            mat = self.x[idx].astype(float)
            expectation = np.add.reduceat(
                self.p[idx, None] * mat, self.start[j:stop] - a, axis=0
            )
            mat -= expand(expectation, self.n[j:stop])
            self.x[idx] = mat
            mat *= np.sqrt(self.p[idx] * expand(self.w[j:stop], self.n[j:stop]))[
                :, None
            ]
            gram += mat.T @ mat
        self.fisher = gram
        self.damping = max(1.0e-8, np.trace(gram) / 128)
        self.system = gram + self.damping * np.eye(len(gram))

    def logprobs(self, z):
        centered = z - expand(np.maximum.reduceat(z, self.start), self.n)
        return centered - expand(
            np.log(np.add.reduceat(np.exp(centered), self.start)), self.n
        )

    def objective(self, step, adv):
        z = self.x @ step.astype(self.x.dtype)
        logp = self.logprobs(self.old + z)
        diff = logp - self.old
        ratio = np.exp(diff[self.chosen])
        clipped = np.clip(ratio, 1 - CLIP, 1 + CLIP)
        active = (ratio - clipped) * adv <= 0
        obj = self.w @ np.minimum(adv * ratio, adv * clipped)
        kl = -self.w @ np.add.reduceat(self.p * diff, self.start)
        return obj, kl, active, ratio, logp

    def gradient(self, current, adv):
        _, _, active, ratio, logp = current
        g = self.w * adv * ratio * active
        jac = -np.exp(logp) * expand(g, self.n)
        jac[self.chosen] += g
        return (self.x.T @ jac.astype(self.x.dtype)).astype(float)

    def optimize(self, name, column):
        adv = self.adv[:, column]
        delta = np.zeros(len(self.system))
        init = current = self.objective(delta, adv)
        records = []
        limit = BUDGET[name]
        for _ in range(STEPS):
            g = self.gradient(current, adv)
            direction = np.linalg.solve(self.system, g)
            magnitude = float(g @ direction)
            if magnitude < 1.0e-16:
                break
            direction *= np.sqrt(2 * limit / magnitude) * 0.65
            for shrink in range(12):
                proposal = delta + direction * 2.0 ** (-shrink)
                trial = self.objective(proposal, adv)
                if trial[0] > current[0] and -1.0e-7 <= trial[1] <= limit:
                    current = trial
                    delta = proposal
                    records.append([float(trial[0] - init[0]), float(trial[1])])
                    break
            else:
                break
        if not records or not np.isfinite(delta).all():
            raise ValueError("no accepted policy change")
        audit = {
            "gain": float(current[0] - init[0]),
            "kl": float(current[1]),
            "clipped": float(self.w @ (~current[2])),
            "norm": float(np.linalg.norm(delta)),
            "damping": float(self.damping),
            "path": records,
        }
        return delta, audit
