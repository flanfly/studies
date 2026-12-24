#!/usr/bin/env -S uv run --script
#
# /// script
# dependencies = [
#   "statsmodels",
#   "numpy",
#   "scipy",
# ]
# ///
#
# Generates the ARMA fixtures under tests/.
#
# Each fixture is a JSON object with a `header` (true orders and window size)
# and a `body` array with one entry per observation. Each body entry holds the
# observation `x`, its delta BIC `dbic` (null when no window fit exists), and
# the window's CSS `phi`/`theta` estimates (empty when none). The delta BIC is
# computed from the *conditional* sum of squares (the same residual recursion
# `arma()` uses) rather than statsmodels' exact-likelihood BIC, so it can be
# checked tightly against the Rust `Fit`.

import json
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

from scipy.optimize import least_squares
from scipy.signal import lfilter

TEST_DIR = Path(__file__).resolve().parent
NAN_DIR = TEST_DIR / "nan"

STABILITY_MARGIN = 1.1
MIN_ROOT_DIST = 0.3


def run():
    # Eight samples of every (ar_order, ma_order) parameter set.
    for old in TEST_DIR.glob("arma*.json"):
        old.unlink()

    seed = 0
    for ar_order, ma_order in [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)]:
        for _ in range(8):
            seed += 1
            testcase(ar_order, ma_order, 1010, 1000, 1, seed)

    run_nan()


def draw_params(ar_order, ma_order, rng):
    while True:
        arparams = rng.uniform(-0.9, 0.9, size=ar_order)
        maparams = rng.uniform(-0.9, 0.9, size=ma_order)
        ap = sm.tsa.ArmaProcess.from_coeffs(arparams, maparams)
        if np.any(np.abs(ap.arroots) <= STABILITY_MARGIN):
            continue
        if np.any(np.abs(ap.maroots) <= STABILITY_MARGIN):
            continue

        if ap.arroots.size > 0 and ap.maroots.size > 0:
            ar_inv = 1.0 / ap.arroots
            ma_inv = 1.0 / ap.maroots
            dist = np.abs(ar_inv[:, None] - ma_inv[None, :])
            if np.min(dist) < MIN_ROOT_DIST:
                continue

        return arparams, maparams


def delta_bic(x, phi, theta):
    """CSS fit of x, starting at (phi, theta).

    Uses the same residuals as `arma()`: mean removed, residuals from index p,
    MA terms min(q, t - p). Returns (phi, theta, dbic) at the CSS minimum.
    """
    p, q = len(phi), len(theta)
    y = x - x.mean()

    def residuals(beta):
        # AR part: w_t = y_t - sum phi_i * y_{t-i}, for t = p ... n-1
        w = y[p:].copy()
        for i in range(p):
            w -= beta[i] * y[p - 1 - i : len(y) - 1 - i]
        # MA part: e_t + sum theta_k * e_{t-k} = w_t, with e = 0 before index p
        return lfilter([1.0], np.r_[1.0, beta[p:]], w)

    r = least_squares(
        residuals,
        np.r_[phi, theta].astype(float),
        method="lm",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    m = len(y) - p
    s = float(r.fun @ r.fun)
    s0 = float(y[p:] @ y[p:])
    dbic = m * np.log(s0 / s) - (p + q) * np.log(m)
    return r.x[:p], r.x[p:], dbic


def fit_missing(x, phi, theta):
    """CSS fit of `x` with missing (NaN) observations skipped.

    Matches `fast_arma::arma`: a residual is only formed when the observation
    and all `p` lags it conditions on are present, so a gap restarts the
    recursion and a leading NaN prefix is equivalent to fitting the valid tail.
    """
    p, q = len(phi), len(theta)
    y = x - np.nanmean(x)
    finite = np.isfinite(y)
    valid = np.zeros(len(y), dtype=bool)
    for t in range(p, len(y)):
        valid[t] = finite[t] and bool(np.all(finite[t - p : t]))

    def residual_vec(beta):
        e = np.zeros(len(y))
        for t in range(p, len(y)):
            if not valid[t]:
                continue
            v = y[t]
            for i in range(p):
                v -= beta[i] * y[t - 1 - i]
            for k in range(min(q, t - p)):
                v -= beta[p + k] * e[t - 1 - k]
            e[t] = v
        return e[p:]

    r = least_squares(
        residual_vec,
        np.r_[phi, theta].astype(float),
        method="lm",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    m = int(valid[p:].sum())
    s = float(r.fun @ r.fun)
    s0 = float(np.sum(y[p:][valid[p:]] ** 2))
    dbic = m * np.log(s0 / s) - (p + q) * np.log(m)
    return r.x[:p], r.x[p:], dbic


def nan_pattern(name, num_obs):
    """Boolean mask of missing positions for a named scenario."""
    missing = np.zeros(num_obs, dtype=bool)
    if name == "lead":
        missing[:40] = True
    elif name == "gap":
        missing[100:112] = True
        missing[200:205] = True
    elif name == "lead_gap":
        missing[:25] = True
        missing[150:160] = True
    else:
        raise ValueError(name)
    return missing


def nan_testcase(ar_order, ma_order, num_obs, win_sz, step, seed, pattern, burnin=500):
    rng = np.random.default_rng(seed)

    while True:
        arparams, maparams = draw_params(ar_order, ma_order, rng)
        ap = sm.tsa.ArmaProcess.from_coeffs(arparams, maparams)
        if not (ap.isstationary and ap.isinvertible):
            continue

        x = ap.generate_sample(num_obs, distrvs=rng.standard_normal, burnin=burnin)

        fit = sm.tsa.ARIMA(x, order=(ar_order, 0, ma_order), trend="c").fit()
        if not fit.mle_retvals.get("converged", True):
            continue

        start_phi, start_theta, d = delta_bic(x, fit.arparams, fit.maparams)
        if d > 10:
            break

    missing = nan_pattern(pattern, num_obs)
    obs = x.copy()
    obs[missing] = np.nan

    dbic = []
    phi = []
    theta = []
    for i in range(0, num_obs - win_sz + 1, step):
        p, t, d = fit_missing(obs[i : i + win_sz], start_phi, start_theta)
        dbic.append(float(d))
        phi.append([float(v) for v in p])
        theta.append([float(v) for v in t])
        start_phi, start_theta = p, t

    body = []
    for i, xi in enumerate(obs):
        xval = None if np.isnan(xi) else float(xi)
        if i < len(dbic):
            body.append(
                {"x": xval, "dbic": dbic[i], "phi": phi[i], "theta": theta[i]}
            )
        else:
            body.append({"x": xval, "dbic": None, "phi": [], "theta": []})

    header = {
        "phi": [float(v) for v in arparams],
        "theta": [float(v) for v in maparams],
        "dbic_window": win_sz,
    }

    fnam = NAN_DIR / f"nan{ar_order}{ma_order}-{pattern}-seed{seed}.json"
    with open(fnam, "w") as f:
        json.dump({"header": header, "body": body}, f)
    print(f"{fnam} written")


def run_nan():
    NAN_DIR.mkdir(exist_ok=True)
    for old in NAN_DIR.glob("*.json"):
        old.unlink()

    seed = 1000
    for ar_order, ma_order in [(1, 1), (2, 1)]:
        for pattern in ["lead", "gap", "lead_gap"]:
            for _ in range(2):
                seed += 1
                nan_testcase(ar_order, ma_order, 320, 300, 1, seed, pattern)


def testcase(ar_order, ma_order, num_obs, win_sz, step, seed, burnin=500):
    rng = np.random.default_rng(seed)

    while True:
        arparams, maparams = draw_params(ar_order, ma_order, rng)
        ap = sm.tsa.ArmaProcess.from_coeffs(arparams, maparams)
        if not (ap.isstationary and ap.isinvertible):
            continue

        x = ap.generate_sample(num_obs, distrvs=rng.standard_normal, burnin=burnin)

        fit = sm.tsa.ARIMA(x, order=(ar_order, 0, ma_order), trend="c").fit()
        if not fit.mle_retvals.get("converged", True):
            continue

        start_phi, start_theta, d = delta_bic(x, fit.arparams, fit.maparams)
        if d > 10:
            dbic = []
            phi = []
            theta = []

            # Start each window from the previous window's CSS result (the
            # first window uses the full-sample result). That skips the
            # per-window statsmodels fit while finding the same minimum.
            for i in range(0, num_obs - win_sz + 1, step):
                p, t, d = delta_bic(x[i : i + win_sz], start_phi, start_theta)
                dbic.append(float(d))
                phi.append([float(v) for v in p])
                theta.append([float(v) for v in t])
                start_phi, start_theta = p, t
            break

    body = []
    for i, xi in enumerate(x):
        if i < len(dbic):
            body.append(
                {
                    "x": float(xi),
                    "dbic": dbic[i],
                    "phi": phi[i],
                    "theta": theta[i],
                }
            )
        else:
            body.append(
                {
                    "x": float(xi),
                    "dbic": None,
                    "phi": [],
                    "theta": [],
                }
            )

    header = {
        "phi": [float(v) for v in arparams],
        "theta": [float(v) for v in maparams],
        "dbic_window": win_sz,
    }

    fnam = TEST_DIR / f"arma{ar_order}{ma_order}-seed{seed}.json"
    with open(fnam, "w") as f:
        json.dump({"header": header, "body": body}, f)
    print(f"{fnam} written")


if __name__ == "__main__":
    if sys.argv[1:] == ["nan"]:
        run_nan()
    else:
        run()
