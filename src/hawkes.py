"""Hawkes process engine: simulation, maximum likelihood, branching ratio and the Ogata residual test.

Model (one event type)
    lambda(t) = mu + sum_{t_i < t} phi(t - t_i),   phi(s) = sum_j a_j * beta_j * exp(-beta_j * s)

Each a_j is the expected number of direct "aftershocks" an event triggers through component j, so the
branching ratio is n = sum_j a_j. n < 1 is the stationary regime; n close to 1 means almost all activity is
self-generated rather than arriving from outside.

Two fits are provided:
* exp:   one exponential component; beta is profiled with a golden-section search on log(beta).
* multi: a fixed grid of decay rates from 0.1 millisecond to 100 seconds (an approximation to a power-law kernel).
         With beta fixed, the log-likelihood is concave in (mu, a), so the optimum is unique.

The bivariate model (buys and sells) uses the same fixed grid with a 2x2 matrix of weights per component.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats

try:
    from numba import njit
except ImportError:  # pragma: no cover - pure Python fallback, same results, slower
    def njit(*a, **k):
        def wrap(f):
            return f
        return wrap if not (len(a) == 1 and callable(a[0])) else a[0]

TAU_GRID = np.array([0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0])  # seconds: 0.1 ms to 100 s
DENSE_TAU_GRID = np.geomspace(1e-5, 300, 16)  # robustness check: 16 time scales from 10 microseconds to 5 minutes
BETA_GRID = 1.0 / TAU_GRID


# ------------------------------------------------------------------ recursions
@njit(cache=True)
def _design(t, betas):
    """R[i, j] = sum_{k < i} exp(-beta_j (t_i - t_k)) and C[i, j] = R at t_i including event i (state after the jump)."""
    n = t.shape[0]
    J = betas.shape[0]
    R = np.zeros((n, J))
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        for j in range(J):
            R[i, j] = math.exp(-betas[j] * dt) * (1.0 + R[i - 1, j])
    return R


@njit(cache=True)
def _design_cross(t, typ, betas, ntypes):
    """R[i, k, j]: excitation at t_i from earlier events of type k through component j."""
    n = t.shape[0]
    J = betas.shape[0]
    R = np.zeros((n, ntypes, J))
    state = np.zeros((ntypes, J))
    last = t[0]
    for i in range(n):
        dt = t[i] - last
        for k in range(ntypes):
            for j in range(J):
                state[k, j] *= math.exp(-betas[j] * dt)
                R[i, k, j] = state[k, j]
        for j in range(J):
            state[typ[i], j] += 1.0
        last = t[i]
    return R


@njit(cache=True)
def _exp_ll(t, T, mu, a, beta):
    """Log-likelihood of the one-exponential model on [0, T]."""
    ll = 0.0
    r = 0.0
    for i in range(t.shape[0]):
        if i > 0:
            r = math.exp(-beta * (t[i] - t[i - 1])) * (1.0 + r)
        ll += math.log(mu + a * beta * r)
    comp = mu * T
    for i in range(t.shape[0]):
        comp += a * (1.0 - math.exp(-beta * (T - t[i])))
    return ll - comp


# ------------------------------------------------------------------ concave inner problem
def _concave_fit(X, c, theta0=None):
    """Maximise sum(log(X @ th)) - c @ th subject to th >= 0 (th[0] = mu > 0). Returns (theta, loglik)."""
    p = X.shape[1]
    th0 = np.full(p, 1e-3) if theta0 is None else np.maximum(theta0, 1e-6)
    th0[0] = max(th0[0], 0.5 * X.shape[0] / c[0])

    def f(th):
        lam = X @ th
        if np.any(lam <= 0):
            return 1e300, np.zeros(p)
        g = X.T @ (1.0 / lam) - c
        return -(np.sum(np.log(lam)) - c @ th), -g

    bounds = [(1e-9, None)] + [(0.0, None)] * (p - 1)
    res = optimize.minimize(f, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                            options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-9})
    return res.x, -res.fun


def fit_poisson(t, T):
    mu = len(t) / T
    return {"mu": mu, "loglik": len(t) * math.log(mu) - mu * T, "k": 1}


def fit_multi(t, T, betas=BETA_GRID):
    """mu and one weight per fixed decay rate. Branching ratio = sum of weights."""
    t = np.ascontiguousarray(t, dtype=np.float64)
    R = _design(t, betas)
    X = np.empty((len(t), len(betas) + 1))
    X[:, 0] = 1.0
    X[:, 1:] = R * betas
    c = np.empty(len(betas) + 1)
    c[0] = T
    c[1:] = np.sum(1.0 - np.exp(-np.outer(T - t, betas)), axis=0)
    th, ll = _concave_fit(X, c)
    return {"mu": float(th[0]), "a": th[1:].tolist(), "betas": list(map(float, betas)), "n": float(th[1:].sum()),
            "loglik": float(ll), "k": len(betas) + 1}


def fit_exp(t, T, lo=1e-2, hi=1e4):
    """One exponential: profile beta (golden section on log beta), with (mu, a) solved exactly for each beta."""
    t = np.ascontiguousarray(t, dtype=np.float64)

    def inner(lb):
        f = fit_multi(t, T, np.array([math.exp(lb)]))
        return f

    cache = {}

    def neg(lb):
        if lb not in cache:
            cache[lb] = inner(lb)
        return -cache[lb]["loglik"]

    # coarse grid, then golden section around the best point
    grid = np.linspace(math.log(lo), math.log(hi), 25)
    vals = [neg(g) for g in grid]
    i = int(np.argmin(vals))
    a_, b_ = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(neg, bounds=(a_, b_), method="bounded", options={"xatol": 1e-6})
    f = inner(res.x)
    beta = float(math.exp(res.x))
    return {"mu": f["mu"], "a": f["a"][0], "beta": beta, "n": f["n"], "half_life_s": math.log(2) / beta,
            "loglik": float(f["loglik"]), "k": 3}


def fit_bivariate(t, typ, T, betas=BETA_GRID):
    """Two types (0 = sell market order, 1 = buy). Weights a[m, k, j]: type k exciting type m through component j."""
    t = np.ascontiguousarray(t, dtype=np.float64)
    typ = np.ascontiguousarray(typ, dtype=np.int64)
    R = _design_cross(t, typ, betas, 2)
    out = {"betas": list(map(float, betas))}
    A = np.zeros((2, 2, len(betas)))
    mus, ll = [0.0, 0.0], 0.0
    for m in range(2):
        idx = typ == m
        X = np.empty((int(idx.sum()), 1 + 2 * len(betas)))
        X[:, 0] = 1.0
        c = np.empty(1 + 2 * len(betas))
        c[0] = T
        for k in range(2):
            X[:, 1 + k * len(betas): 1 + (k + 1) * len(betas)] = R[idx, k, :] * betas
            tk = t[typ == k]
            c[1 + k * len(betas): 1 + (k + 1) * len(betas)] = np.sum(1.0 - np.exp(-np.outer(T - tk, betas)), axis=0)
        th, l = _concave_fit(X, c)
        mus[m] = float(th[0])
        A[m] = th[1:].reshape(2, len(betas))
        ll += l
    G = A.sum(axis=2)  # branching matrix: G[m, k] expected type-m children of one type-k event
    out.update({"mu": mus, "a": A.tolist(), "branching_matrix": G.tolist(),
                "spectral_radius": float(max(abs(np.linalg.eigvals(G)))), "loglik": float(ll), "k": 2 + 4 * len(betas)})
    return out


# ------------------------------------------------------------------ Ogata residuals
def residuals(t, T, mu, a, betas):
    """Time-rescaled inter-event times tau_i = Lambda(t_i) - Lambda(t_{i-1}); iid Exp(1) if the model is right.

    The first value integrates from 0 to t_1.
    """
    t = np.asarray(t, dtype=np.float64)
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    betas = np.atleast_1d(np.asarray(betas, dtype=np.float64))
    R = _design(np.ascontiguousarray(t), betas)
    dt = np.diff(np.concatenate([[0.0], t]))
    post = np.vstack([np.zeros((1, len(betas))), R[:-1] + 1.0])  # state just after the previous event
    tau = mu * dt + np.sum(a * post * (1.0 - np.exp(-np.outer(dt, betas))), axis=1)
    return tau


def ogata_test(tau) -> dict:
    """Kolmogorov-Smirnov test of the rescaled times against Exp(1), plus a lag-1 autocorrelation check."""
    tau = np.asarray(tau)
    ks = stats.kstest(tau, "expon")
    x = tau - tau.mean()
    ac1 = float(np.dot(x[:-1], x[1:]) / np.dot(x, x))
    n = len(tau)
    return {"n": int(n), "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue), "ks_crit_5pct": 1.358 / math.sqrt(n),
            "mean": float(tau.mean()), "acf1": ac1, "acf1_band": 1.96 / math.sqrt(n)}


def qq_points(tau, m=60) -> dict:
    p = (np.arange(1, m + 1) - 0.5) / m
    return {"theoretical": (-np.log(1 - p)).tolist(), "empirical": np.quantile(tau, p).tolist()}


# ------------------------------------------------------------------ simulation
class Mulberry32:
    """Tiny seeded generator shared with the dashboard, so Python and JavaScript simulate identical paths."""

    def __init__(self, seed: int):
        self.a = seed & 0xFFFFFFFF

    def random(self) -> float:
        self.a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0


def simulate(mu, a, betas, T, seed=1, max_events=2_000_000):
    """Ogata thinning. Returns event times on [0, T]."""
    a = np.atleast_1d(np.asarray(a, dtype=float))
    betas = np.atleast_1d(np.asarray(betas, dtype=float))
    rng = Mulberry32(seed)
    s = np.zeros(len(betas))  # excitation state per component (sum of exp decays)
    t, out = 0.0, []
    while len(out) < max_events:
        lam_bar = mu + float(np.sum(a * betas * s))
        u = rng.random()
        w = -math.log(1.0 - u) / lam_bar
        t += w
        if t > T:
            break
        s *= np.exp(-betas * w)
        lam = mu + float(np.sum(a * betas * s))
        if rng.random() * lam_bar <= lam:
            out.append(t)
            s += 1.0
    return np.array(out)


def omori_fit(a, betas, lags):
    """Least-squares fit of an Omori-type power law K / (c + s)^(1 + theta) to the fitted multi-exponential kernel."""
    a = np.asarray(a); betas = np.asarray(betas); lags = np.asarray(lags)
    phi = np.array([np.sum(a * betas * np.exp(-betas * s)) for s in lags])
    ok = phi > 0
    y = np.log(phi[ok]); x = lags[ok]

    def resid(p):
        lk, lc, th = p
        return lk - (1 + th) * np.log(np.exp(lc) + x) - y

    r = optimize.least_squares(resid, x0=[0.0, math.log(1e-3), 0.3],
                               bounds=([-50.0, math.log(1e-6), -0.9], [50.0, math.log(100.0), 5.0]))
    lk, lc, th = r.x
    return {"theta": float(th), "c_s": float(math.exp(lc)), "log_K": float(lk), "kernel": phi.tolist()}
