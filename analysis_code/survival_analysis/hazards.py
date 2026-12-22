import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats
from risk_weeks import LABELS


def duration_group(w):
    return np.searchsorted([1, 2, 3, 4, 8, 13, 26], w, side="left")


def likelihood(eta, y):
    z = np.exp(np.clip(eta, -700, 300))
    prob = -np.expm1(-z)
    ll = np.where(y, np.log(prob), -z)
    return float(ll.sum())


def working(eta, y):
    z = np.exp(np.clip(eta, -700, 300))
    s1 = np.zeros_like(z)
    use = z < 50
    s1[use] = z[use] / np.expm1(z[use])
    s1[~use] = z[~use] * np.exp(-z[~use]) / (1 - np.exp(-z[~use]))
    curvature1 = s1 * (z + s1 - 1)
    small = z < 1e-5
    curvature1[small] = z[small] / 2 - z[small] ** 2 / 6
    return np.where(y, s1, -z), np.where(y, curvature1, z)


def grouped_fit(x, outcome, clusters):
    X = x.to_numpy(dtype=float)
    y = np.asarray(outcome, dtype=bool)

    Q, R = linalg.qr(X, mode="economic")
    rank = np.linalg.matrix_rank(R)
    if rank < X.shape[1]:
        raise ValueError(
            f"Aliased covariates (rank {rank}/{X.shape[1]}): {list(x.columns)}"
        )
    theta = R[:, 0] * np.log(-np.log1p(-y.mean()))
    for iteration in range(80):
        eta = Q @ theta
        s, w = working(eta, y)
        grad = Q.T @ s
        H = Q.T @ (Q * w[:, None])
        step = linalg.solve(H, grad, assume_a="pos")
        if np.sqrt(max(0, grad @ step)) < 2e-5:
            break
        old = likelihood(eta, y)
        inc = Q @ step
        alpha = 1.0
        while (
            likelihood(eta + alpha * inc, y) < old + 1e-4 * alpha * (grad @ step) - 1e-9
        ):
            alpha /= 2
            if alpha < 1e-11:
                raise RuntimeError("Newton line search failed")
        theta += alpha * step
    else:
        raise RuntimeError("Model did not converge")
    B = linalg.solve_triangular(R, np.eye(len(theta)))
    Hinv = linalg.solve(H, np.eye(len(theta)), assume_a="pos")
    idn = np.unique(clusters, return_inverse=True)[1]
    scores = np.column_stack([np.bincount(idn, s * Q[:, j]) for j in range(Q.shape[1])])
    g = len(scores)
    meat = scores.T @ scores * (g / (g - 1)) * ((len(y) - 1) / (len(y) - len(theta)))
    V = B @ Hinv @ meat @ Hinv @ B.T
    return B @ theta, V, eta, iteration + 1


def export_effect(b, se):
    return dict(
        beta=b,
        se=se,
        HR=np.exp(b),
        lower95=np.exp(b - 1.95996398454 * se),
        upper95=np.exp(b + 1.95996398454 * se),
        p=2 * stats.norm.sf(abs(b / se)),
    )


def matrix(d, stage=3, lag=0, hist=7, prob=False, interact=False, total_only=False):
    x = pd.DataFrame({"intercept": np.ones(len(d))}, index=d.index)
    for name, values in [
        ("weekband", duration_group(d.week.to_numpy())),
        ("month", d.month),
        ("year", d.year),
    ]:
        for val in sorted(np.unique(values))[1:]:
            x[f"{name}_{val}"] = np.asarray(values == val, float)
    t = f"t{lag}_"
    n = d[t + "contacts"]
    x["any_reply"] = (n > 0).astype(float)
    x["reply_count_log1p"] = np.log1p(n)
    x["reply_mean_words_log1p"] = np.log1p(
        d[t + "words"] / (n - d[t + "blank"]).clip(lower=1)
    )
    x["expert_share"] = d[t + "expert"] / n.clip(lower=1)
    x["blank_share"] = d[t + "blank"] / n.clip(lower=1)
    x = x[[k for k in x if k == "intercept" or np.ptp(x[k]) > 0]].copy()
    x["any_student_post"] = (d[f"s{hist}_posts"] > 0).astype(float)
    for k in ("posts",) if total_only else ("starters", "replies"):
        x[k] = d[f"s{hist}_{k}"]
    if stage >= 2:
        for k in ("mean_words", "mean_unique"):
            x[k] = d[f"s{hist}_{k}"] / 5
    if stage >= 3:
        for k in LABELS:
            x[k] = d[t + ("prob_" if prob else "pred_") + k]
        if interact:
            for k in LABELS:
                x["later_" + k] = x[k] * (d.week > 1)
    return x


def weibull(x, d):
    X = x[[k for k in x if not k.startswith("weekband_")]]
    Q, R = linalg.qr(X.to_numpy(dtype=float), mode="economic")
    n = len(X)
    y = d.event.to_numpy(dtype=bool)
    wnum = d.week.to_numpy(dtype=float)
    week, idx = np.unique(wnum, return_inverse=True)
    hi = np.log(week)
    lo = np.log(np.maximum(week - 1, 1))
    start = week > 1

    def terms(logk):
        k = np.exp(logk)
        v, u = np.exp(k * hi), np.exp(k * lo) * start
        delta = v - u
        h1 = (v * hi - u * lo) / delta
        h2 = (v * hi**2 - u * lo**2) / delta - h1 * h1
        return np.log(delta)[idx], (k * h1)[idx], (k * h1 + k * k * h2)[idx]

    def profile(logk, detail=False):
        off, d1, d2 = terms(logk)
        theta = R[:, 0] * (np.log(-np.log1p(-y.mean())) - np.mean(off))
        for i in range(60):
            eta = off + Q @ theta
            score, wt = working(eta, y)
            grad = Q.T @ score
            step = linalg.solve(Q.T @ (wt[:, None] * Q), grad, assume_a="pos")
            if grad @ step < 1.0e-10:
                break
            ll = likelihood(eta, y)
            a = 1.0
            inc = Q @ step
            while likelihood(eta + a * inc, y) < ll + 1e-4 * a * (grad @ step) - 1e-8:
                a /= 2
                if a < 1.0e-11:
                    raise ValueError("Weibull line search")
            theta += a * step
        else:
            raise ValueError("Weibull convergence")
        if detail:
            return theta, eta, score, wt, d1, d2
        return -likelihood(eta, y)

    opt = optimize.minimize_scalar(
        profile,
        bounds=(np.log(0.05), np.log(3)),
        method="bounded",
        options={"xatol": 2e-8},
    )
    assert opt.success and 0.051 < np.exp(opt.x) < 2.99
    theta, eta, s, wt, d1, d2 = profile(opt.x, True)
    Z = np.column_stack([Q, d1])
    H = Z.T @ (wt[:, None] * Z)
    H[-1, -1] -= s @ d2
    bread = linalg.solve(H, np.eye(len(H)), assume_a="pos")
    index = np.unique(d.account, return_inverse=True)[1]
    g = index.max() + 1
    sc = np.stack([np.bincount(index, s * col) for col in Z.T], axis=1)
    tr = linalg.block_diag(linalg.solve_triangular(R, np.eye(len(theta))), 1)
    V = (
        tr
        @ bread
        @ (sc.T @ sc * (g / (g - 1)) * ((n - 1) / (n - Z.shape[1])))
        @ bread
        @ tr.T
    )
    assert abs(s @ d1) / (max(1.0, np.sqrt(H[-1, -1]))) < 1e-4
    return list(X.columns) + ["log_shape"], tr @ np.r_[theta, opt.x], V, eta