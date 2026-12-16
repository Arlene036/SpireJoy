import functools
import json
import pathlib
from collections import Counter

from metrics import measure

P = pathlib.Path
DB = json.loads(
    P("../sts2-rs/crates/sts2-workbench/data/game/card_db.json").read_text()
)


def norm(s):
    return s.upper().replace("_", "").removeprefix("CARD.").removesuffix("CARD")


names = {norm(k): k for k in DB}


@functools.cache
def roles(k):
    v = DB.get(names.get(norm(k), k), {})
    desc = v.get("desc", "").lower()
    tags = ["防御"] if k == "SIDESTEP" else []
    if v.get("type") == "Attack" or "poison" in desc:
        tags.append("输出")
    if v.get("block") or "block" in desc:
        tags.append("防御")
    if v.get("draw") or "draw " in desc:
        tags.append("过牌")
    if "exhaust" in desc:
        tags.append("烧牌相关")
    if "discard" in desc or "sly" in desc:
        tags.append("弃牌相关")
    if v.get("energy") or "gain" in desc and "energy" in desc:
        tags.append("回费")
    if v.get("cost", 1) >= 2:
        tags.append("高费")
    if v.get("cost") == 0:
        tags.append("零费")
    if v.get("type") == "Power":
        tags.append("能力")
    return tags


def concepts(d):
    cards = [names.get(norm(p[0]), "") for p in d["deck"]]
    count = Counter(t for c in cards for t in roles(c))
    result = [
        f"第{d['act']}幕",
        "薄" if len(cards) < 17 else "中" if len(cards) < 26 else "厚",
    ]
    for t, low, high in [
        ("输出", 7, 10),
        ("防御", 6, 9),
        ("过牌", 2, 4),
        ("烧牌相关", 1, 3),
        ("弃牌相关", 1, 3),
        ("回费", 1, 2),
        ("高费", 2, 4),
        ("能力", 1, 3),
    ]:
        result.append(
            t + ("少" if count[t] < low else "中" if count[t] < high else "多")
        )
    return result


def options(d):
    return [
        d["cards"][a["idx"]].removeprefix("CARD.")
        if a.get("idx") is not None
        else "SKIP"
        for a in d["actions"]
    ]


def features(d, width):
    state = concepts(d)[: width + 2]
    for k in options(d):
        tags = roles(k) if k != "SKIP" else ["跳过"]
        yield ["牌/" + k] + tags + [s + "→" + t for s in state for t in tags]


def score(w, p, width=8):
    return [sum(w.get(f, 0) for f in row) for row in features(p, width)]


def top_two(p):
    t = p["teacher"]
    rest = [j for j in range(len(p["actions"])) if j != t]
    return [t, max(rest, key=p["logits"].__getitem__)] if rest else [t]


def preference(w, p, weight=1.0):
    """Positive margin selects the second-ranked action. Keep teacher on ties."""
    pair = top_two(p)
    if len(pair) == 1:
        return -float("inf")
    a, b = pair
    values = score(w, p)
    return weight * (values[b] - values[a]) - 1.5


def pick(w, p, mode, rng):
    if mode in ("cb4", "cb8"):
        v = score(w, p, int(mode[-1]))
        return max(range(len(v)), key=v.__getitem__)
    if mode == "sample":
        from scipy.special import expit

        swap = rng.random() < expit(preference(w, p))
    else:
        swap = preference(w, p, {"joint": 1, "strong": 2, "warm": 1}[mode]) > 0
    return top_two(p)[int(swap)]


def warm_start(ds, width):
    """Regularized, outcome-weighted conditional logit."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.sparse import csr_matrix
    from scipy.special import logsumexp, softmax

    rows = []
    labels = []
    ratios = []
    vocabulary = {}
    for d in ds:
        ratio = 4 if measure(d)["fun"] else 1 if d["outcome"] == "won" else 0.35
        for p in d["picks"]:
            rows.append(list(features(p, width)))
            labels.append(p["selected"])
            ratios.append(ratio)
    n = max(map(len, rows))
    ids = []
    js = []
    mask = np.full((len(rows), n), -1e6)
    for i, row in enumerate(rows):
        for j, x in enumerate(row):
            mask[i, j] = 0
            for key in x:
                ids.append(i * n + j)
                js.append(vocabulary.setdefault(key, len(vocabulary)))
    X = csr_matrix(
        (np.ones(len(js)), (ids, js)), shape=(len(rows) * n, len(vocabulary))
    )
    y = np.eye(n)[labels]
    weight = np.array(ratios) / np.mean(ratios)

    def loss(w):
        z = (X @ w).reshape(mask.shape) + mask
        ce = logsumexp(z, axis=1) - (y * z).sum(1)
        return weight @ ce + 1.5 * (w @ w), X.T @ (
            (softmax(z, axis=1) - y) * weight[:, None]
        ).ravel() + 3 * w

    res = minimize(
        loss,
        np.zeros(len(vocabulary)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400},
    )
    if not res.success:
        raise ValueError(res.message)
    return dict(zip(vocabulary, res.x.tolist())), {
        "decisions": len(rows),
        "loss": float(res.fun),
        "steps": res.nit,
    }
