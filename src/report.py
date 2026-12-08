"""Fit every one-hour window and write outputs/metrics.json (the single source for README numbers).

    python src/report.py
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import hawkes as H
from data import CFG, RAW, load_day, market_orders, windows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
LAGS = np.geomspace(1e-4, 300, 80)
MIN_EVENTS = 500
NULL_SIMS = 10


def M_SYMS(rows):
    return [s for s in CFG["symbols"] if any(r["symbol"] == s for r in rows)]


def fit_window(args):
    symbol, day, hour, t, buy = args
    T = 3600.0
    n = len(t)
    if n < MIN_EVENTS:
        return None
    p = H.fit_poisson(t, T)
    e = H.fit_exp(t, T)
    m = H.fit_multi(t, T)
    b = H.fit_bivariate(t, buy.astype(np.int64), T)
    tp = H.residuals(t, T, p["mu"], 0.0, 1.0)
    te = H.residuals(t, T, e["mu"], e["a"], e["beta"])
    tm = H.residuals(t, T, m["mu"], m["a"], m["betas"])
    om = H.omori_fit(m["a"], m["betas"], LAGS)
    dense = H.fit_multi(t, T, 1.0 / H.DENSE_TAU_GRID)
    td = H.residuals(t, T, dense["mu"], dense["a"], dense["betas"])
    G = np.array(b["branching_matrix"])
    aic = {k: 2 * f["k"] - 2 * f["loglik"] for k, f in (("poisson", p), ("exp", e), ("multi", m), ("bivariate", b))}
    return {
        "symbol": symbol, "day": day, "hour": hour, "events": n, "rate": n / T, "buy_share": float(buy.mean()),
        "poisson": p, "exp": e, "multi": m,
        "bivariate": {"mu": b["mu"], "branching_matrix": b["branching_matrix"], "spectral_radius": b["spectral_radius"],
                      "self_share": float(np.trace(G) / G.sum()) if G.sum() > 0 else float("nan"), "loglik": b["loglik"], "k": b["k"]},
        "lr_exp_vs_poisson": 2 * (e["loglik"] - p["loglik"]),
        "lr_multi_vs_exp": 2 * (m["loglik"] - e["loglik"]),
        "aic": aic,
        "ogata": {"poisson": H.ogata_test(tp), "exp": H.ogata_test(te), "multi": H.ogata_test(tm)},
        "dense": {"n": dense["n"], "loglik": dense["loglik"], "ks_D": H.ogata_test(td)["ks_D"]},
        "qq": {"poisson": H.qq_points(tp), "exp": H.qq_points(te), "multi": H.qq_points(tm)},
        "omori": {"theta": om["theta"], "c_s": om["c_s"], "log_K": om["log_K"]},
        "kernel": om["kernel"],
        "endogenous_share_of_rate": 1 - m["mu"] / (n / T),
        "fano": {str(w): float(np.var(c := np.bincount((t // w).astype(np.int64), minlength=int(T / w))[: int(T / w)]) / c.mean())
                 for w in (0.1, 1.0, 10.0)},
    }


def day_fit(args):
    """Same model on a whole day in one window: ignores the intraday swing in the baseline rate."""
    symbol, day, t = args
    m = H.fit_multi(t, 86400.0)
    return {"symbol": symbol, "day": day, "events": int(len(t)), "n": m["n"], "a": m["a"], "mu": m["mu"]}


def showcase(symbol, day, hour, rows, ev_by_key):
    """The busiest two minutes of a given window, with the state needed to continue the recursion."""
    r = next(x for x in rows if x["symbol"] == symbol and x["day"] == day and x["hour"] == hour)
    ev = ev_by_key[(symbol, day)]
    t, buy = next((tt, bb) for h, tt, bb in windows(ev, day, [hour]))
    # pick the two-minute slice with the most events
    edges = np.arange(0, 3600 - 120 + 1, 10)
    counts = np.searchsorted(t, edges + 120) - np.searchsorted(t, edges)
    s0 = float(edges[int(np.argmax(counts))])
    i, j = np.searchsorted(t, [s0, s0 + 120])
    betas = np.array(r["multi"]["betas"])
    R = H._design(np.ascontiguousarray(t[: j]), betas)
    state0 = np.zeros(len(betas))  # excitation at s0 from the events before the slice, decayed to s0
    if i > 0:
        last = t[i - 1]
        state0 = (R[i - 1] + 1.0) * np.exp(-betas * (s0 - last))
    sl = t[i:j] - s0
    mu, a = r["multi"]["mu"], np.array(r["multi"]["a"])
    grid = np.linspace(0, 120, 2401)
    # intensity on the grid (left limits) for the parity test
    lam = []
    k = 0
    st = state0.copy()
    tl = 0.0
    for g in grid:
        while k < len(sl) and sl[k] < g:
            st = st * np.exp(-betas * (sl[k] - tl)) + 1.0
            tl = sl[k]
            k += 1
        lam.append(float(mu + np.sum(a * betas * st * np.exp(-betas * (g - tl)))))
    # residuals inside the slice
    tau, st, tl = [], state0.copy(), 0.0
    for x in sl:
        dt = x - tl
        tau.append(float(mu * dt + np.sum(a * st * (1 - np.exp(-betas * dt)))))
        st = st * np.exp(-betas * dt) + 1.0
        tl = x
    fano = {}
    for w in (0.01, 0.1, 1.0, 10.0, 60.0):
        c = np.bincount((t // w).astype(np.int64), minlength=int(3600 / w))[: int(3600 / w)]
        fano[str(w)] = float(c.var() / c.mean())
    return {"symbol": symbol, "day": day, "hour": hour, "start_s": s0, "fano": fano, "events_hour": int(len(t)), "t": sl.tolist(), "buy": buy[i:j].astype(int).tolist(),
            "state0": state0.tolist(), "mu": mu, "a": a.tolist(), "betas": betas.tolist(), "grid": grid.tolist(),
            "lambda": lam, "tau": tau}


def median_kernel_weights(R):
    """Median of the fitted weights per time scale (the kernel is linear in the weights)."""
    return np.median(np.array([r["multi"]["a"] for r in R]), axis=0), np.array(R[0]["multi"]["betas"])


def summarise(rows, sym=None):
    R = [r for r in rows if sym is None or r["symbol"] == sym]
    q = lambda xs: {"median": float(np.median(xs)), "p10": float(np.percentile(xs, 10)), "p90": float(np.percentile(xs, 90)),
                    "min": float(np.min(xs)), "max": float(np.max(xs))}
    pass_rate = lambda m: float(np.mean([r["ogata"][m]["ks_p"] > 0.05 for r in R]))
    return {
        "windows": len(R), "events": int(sum(r["events"] for r in R)),
        "rate": q([r["rate"] for r in R]),
        "n_multi": q([r["multi"]["n"] for r in R]), "n_exp": q([r["exp"]["n"] for r in R]),
        "half_life_exp_s": q([r["exp"]["half_life_s"] for r in R]),
        "spectral_radius": q([r["bivariate"]["spectral_radius"] for r in R]),
        "self_share": q([r["bivariate"]["self_share"] for r in R]),
        "omori_theta": q([r["omori"]["theta"] for r in R]),
        "endogenous_share": q([r["endogenous_share_of_rate"] for r in R]),
        "ks_D": {m: q([r["ogata"][m]["ks_D"] for r in R]) for m in ("poisson", "exp", "multi")},
        "ks_pass_rate": {m: pass_rate(m) for m in ("poisson", "exp", "multi")},
        "acf1": {m: q([r["ogata"][m]["acf1"] for r in R]) for m in ("poisson", "exp", "multi")},
        "lr_exp_vs_poisson": q([r["lr_exp_vs_poisson"] for r in R]),
        "lr_multi_vs_exp": q([r["lr_multi_vs_exp"] for r in R]),
        "aic_best": {m: int(sum(min(r["aic"], key=r["aic"].get) == m for r in R)) for m in ("poisson", "exp", "multi")},
        "n_above_09": int(sum(r["multi"]["n"] > 0.9 for r in R)),
        "fano": {w: q([r["fano"][w] for r in R]) for w in ("0.1", "1.0", "10.0")},
        "n_at_or_above_1": int(sum(r["multi"]["n"] >= 1.0 for r in R)),
        "omori_median_kernel": {k: v for k, v in H.omori_fit(*median_kernel_weights(R), LAGS).items() if k != "kernel"},
        "omori_theta_at_bound": int(sum(r["omori"]["theta"] > 4.99 for r in R)),
        "n_dense": q([r["dense"]["n"] for r in R]),
        "n_dense_minus_multi": q([r["dense"]["n"] - r["multi"]["n"] for r in R]),
        "ks_D_dense": q([r["dense"]["ks_D"] for r in R]),
    }


def main():
    OUT.mkdir(exist_ok=True)
    jobs, day_jobs, prep, ev_by_key = [], [], [], {}
    for s in CFG["symbols"]:
        for d in CFG["days"]:
            if not (RAW / f"{s}_{d}.npz").exists():
                continue
            ev = market_orders(load_day(s, d))
            ev_by_key[(s, d)] = ev
            prep.append({"symbol": s, "day": d, "aggtrades": ev["n_aggtrades"], "events": ev["n_events"], "tied": ev["n_tied"],
                         "multi_level_orders": int(np.sum(ev["levels"] > 1)), "buy_share": float(ev["buy"].mean())})
            for h, t, b in windows(ev, d):
                jobs.append((s, d, h, t, b))
            import datetime as dt
            start = dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp() * 1e6
            tt = (ev["t_us"] - start) / 1e6
            day_jobs.append((s, d, tt[(tt >= 0) & (tt < 86400)]))
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2))) as ex:
        rows = [r for r in ex.map(fit_window, jobs, chunksize=2) if r is not None]
        days = list(ex.map(day_fit, day_jobs))
    rows.sort(key=lambda r: (r["symbol"], r["day"], r["hour"]))
    first = [r for r in rows if r["symbol"] == CFG["symbols"][0]]
    med = float(np.median([r["events"] for r in first]))
    typical = min(first, key=lambda r: abs(r["events"] - med))  # the hour with the median number of orders
    show = showcase(typical["symbol"], typical["day"], typical["hour"], rows, ev_by_key)
    # null calibration: what the multi-exponential fit reports on memoryless Poisson hours at the median observed rate
    null = []
    for s_ in M_SYMS(rows):
        rate = float(np.median([r["rate"] for r in rows if r["symbol"] == s_]))
        for k in range(NULL_SIMS):
            tt = np.cumsum(np.random.default_rng(1000 + k).exponential(1 / rate, int(rate * 3600 * 1.2) + 100))
            tt = tt[tt < 3600.0]
            f = H.fit_multi(tt, 3600.0)
            null.append({"symbol": s_, "n": f["n"], "lr": 2 * (f["loglik"] - H.fit_poisson(tt, 3600.0)["loglik"])})
    # simulation check for the dashboard simulator (identical seeded path in JavaScript)
    sims = []
    for seed, mu, n, tau in ((7, 5.0, 0.0, 0.5), (11, 5.0, 0.5, 0.5), (13, 2.0, 0.9, 0.2), (17, 1.0, 0.97, 1.0)):
        ts = H.simulate(mu, n, 1.0 / tau, 120.0, seed=seed)
        sims.append({"seed": seed, "mu": mu, "n": n, "tau": tau, "T": 120.0, "t": ts.tolist()})
    metrics = {
        "meta": {"symbols": CFG["symbols"], "days": CFG["days"], "tau_grid_s": H.TAU_GRID.tolist(), "lags": LAGS.tolist(),
                 "window_s": 3600, "min_events": MIN_EVENTS, "source": CFG["source"]},
        "prep": prep,
        "summary": {"all": summarise(rows), **{s: summarise(rows, s) for s in CFG["symbols"] if any(r["symbol"] == s for r in rows)}},
        "day_fits": days,
        "windows": rows,
        "showcase": show,
        "null": {"sims": null, **{s_: {"n_max": max(x["n"] for x in null if x["symbol"] == s_),
                                       "n_median": float(np.median([x["n"] for x in null if x["symbol"] == s_])),
                                       "lr_max": max(x["lr"] for x in null if x["symbol"] == s_)} for s_ in M_SYMS(rows)}},
        "sims": sims,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, default=float))
    return metrics


if __name__ == "__main__":
    import time
    t0 = time.time()
    m = main()
    for k, v in m["summary"].items():
        print(k, v["windows"], v["events"], "n_multi", round(v["n_multi"]["median"], 3), "n_exp", round(v["n_exp"]["median"], 3),
              "halflife", round(v["half_life_exp_s"]["median"], 4), "rho", round(v["spectral_radius"]["median"], 3),
              "self", round(v["self_share"]["median"], 3), "theta", round(v["omori_theta"]["median"], 3),
              "KS D", {mm: round(v["ks_D"][mm]["median"], 4) for mm in v["ks_D"]}, "pass", v["ks_pass_rate"], "aic", v["aic_best"])
    for d in m["day_fits"]:
        print("day", d["symbol"], d["day"], d["events"], round(d["n"], 3))
    print(m["prep"])
    print(f"{time.time() - t0:.0f}s")
