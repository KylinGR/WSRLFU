"""Frozen licensed-receipt and cross-view citation writer on numerical RGB grades."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
CHANNELS = ("context", "target", "raw")
MASKS = ((0, 1), (0, 1, 2))
NAMES = ("contextual", "anchored", "local", "original")


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def licensed(row, frame, category, sign):
    return row["gold"][frame][category] == sign and (
        sign == 0 or row["iou"][frame][category] >= 0.5)


def signed_grade(row, channel, i, c, requested):
    ch = row["channels"][channel]
    sign = ch["sign"][i][c]
    return 0.0 if sign < 0 else (
        (1 if sign == requested else -1) * ch["grade"][i][c] / 1000.0)


def features(row, frame, category, sign, acquired, multi):
    # Channel scores are evidence for the requested polarity in [-1, 1].
    own = [signed_grade(row, ch, frame, category, sign) for ch in CHANNELS]
    out = [1., float(sign), float(category == 1), float(category == 2),
           float(frame == 1), float(frame == 2), *own,
           *[v * sign for v in own], *[v * v for v in own]]
    if multi:
        for lag in (1, 2):
            adjacent = [t for t in acquired if abs(t - frame) == lag and not row["missing"][t]]
            other = [sum(signed_grade(row, ch, t, category, sign) for t in adjacent)
                     / max(1, len(adjacent)) for ch in CHANNELS]
            out.extend([float(len(adjacent)), *other, *[v * sign for v in other],
                        *[a * b for a, b in zip(own, other)]])
    return out


def fit(training, multi):
    x, y = [], []
    for r in training:
        for acquired in MASKS:
            for i in acquired:
                for c in range(3):
                    sign = r["channels"]["context"]["sign"][i][c]
                    if sign in (0, 1):
                        x.append(features(r, i, c, sign, acquired, multi))
                        y.append(licensed(r, i, c, sign))
    x, y = np.array(x), np.array(y, dtype=float)

    def loss(w):
        eta = x @ w
        value = np.logaddexp(0., eta).sum() - y @ eta + .5 * (w[1:] @ w[1:])
        grad = x.T @ (expit(eta) - y)
        grad[1:] += w[1:]
        return value, grad

    answer = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                      options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 1000, "maxcor": 20})
    if not answer.success:
        raise RuntimeError(answer.message)
    return {"weights": np.round(answer.x, 8).tolist(), "training_events": len(y),
            "licensed_training_events": int(y.sum()), "features": x.shape[1]}


def priority(row, candidate, c, mask, which, params):
    sign = row["channels"]["context"]["sign"][candidate][c]
    if which == "original":
        return row["channels"]["context"]["grade"][candidate][c]
    support = (0, 1) if which == "anchored" and candidate in (0, 1) else mask
    multi = which != "local"
    weights = params["multi" if multi else "local"]["weights"]
    return float(np.dot(features(row, candidate, c, sign, support, multi), weights))
