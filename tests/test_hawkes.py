import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hawkes as H  # noqa: E402
from data import market_orders  # noqa: E402


@pytest.fixture(scope="module")
def exp_path():
    return H.simulate(1.0, 0.6, 5.0, 20_000, seed=3), 20_000.0


def brute_ll(t, T, mu, a, beta):
    lam = [mu + a * beta * np.sum(np.exp(-beta * (x - t[t < x]))) for x in t]
    return np.sum(np.log(lam)) - mu * T - a * np.sum(1 - np.exp(-beta * (T - t)))


def test_recursive_likelihood_equals_brute_force():
    t = np.sort(np.random.default_rng(1).uniform(0, 50, 300))
    assert H._exp_ll(t, 50.0, 2.0, 0.4, 3.0) == pytest.approx(brute_ll(t, 50.0, 2.0, 0.4, 3.0), rel=1e-12)


def test_concave_fit_matches_exp_likelihood():
    t = H.simulate(2.0, 0.5, 4.0, 3000, seed=9)
    f = H.fit_multi(t, 3000.0, np.array([4.0]))
    assert f["loglik"] == pytest.approx(H._exp_ll(t, 3000.0, f["mu"], f["a"][0], 4.0), rel=1e-10)


def test_mle_recovers_exponential_parameters(exp_path):
    t, T = exp_path
    f = H.fit_exp(t, T)
    assert abs(f["mu"] - 1.0) < 0.06 and abs(f["n"] - 0.6) < 0.03 and abs(f["beta"] - 5.0) < 0.35


def test_mle_recovers_multi_exponential_weights():
    betas = np.array([100.0, 5.0, 0.2])
    t = H.simulate(2.0, [0.3, 0.2, 0.2], betas, 5000, seed=5)
    f = H.fit_multi(t, 5000.0, betas)
    assert np.allclose(f["a"], [0.3, 0.2, 0.2], atol=0.04)
    assert abs(f["n"] - 0.7) < 0.03


def test_poisson_gives_zero_branching():
    t = np.cumsum(np.random.default_rng(4).exponential(0.2, 20_000))
    t = t[t < 3600]
    f = H.fit_multi(t, 3600.0)
    lr = 2 * (f["loglik"] - H.fit_poisson(t, 3600.0)["loglik"])
    # slow components soak up a little noise on a finite window, but the gain over Poisson is not significant
    assert f["n"] < 0.15 and lr < 12.6  # 12.6 = chi-square(6) 95% quantile, conservative for boundary parameters


def test_ogata_accepts_true_model_and_rejects_poisson(exp_path):
    t, T = exp_path
    f = H.fit_exp(t, T)
    good = H.ogata_test(H.residuals(t, T, f["mu"], f["a"], f["beta"]))
    bad = H.ogata_test(H.residuals(t, T, len(t) / T, 0.0, 1.0))
    assert good["ks_p"] > 0.05 and abs(good["acf1"]) < good["acf1_band"]
    assert bad["ks_p"] < 1e-10


def test_compensator_adds_up(exp_path):
    t, T = exp_path
    f = H.fit_exp(t, T)
    tau = H.residuals(t, T, f["mu"], f["a"], f["beta"])
    tail = f["mu"] * (T - t[-1]) + f["a"] * np.sum(np.exp(-f["beta"] * (t[-1] - t)) * (1 - np.exp(-f["beta"] * (T - t[-1]))))
    assert tau.sum() + tail == pytest.approx(f["mu"] * T + f["a"] * np.sum(1 - np.exp(-f["beta"] * (T - t))), rel=1e-9)


def test_bivariate_recovers_cross_excitation():
    # buys excite buys strongly, sells excite sells weakly, no cross terms: simulate two independent processes and merge
    tb = H.simulate(1.0, 0.6, 10.0, 4000, seed=21)
    ts = H.simulate(1.0, 0.2, 10.0, 4000, seed=22)
    t = np.concatenate([ts, tb]); typ = np.concatenate([np.zeros(len(ts), int), np.ones(len(tb), int)])
    o = np.argsort(t)
    b = H.fit_bivariate(t[o], typ[o], 4000.0, np.array([10.0]))
    G = np.array(b["branching_matrix"])
    assert abs(G[1, 1] - 0.6) < 0.05 and abs(G[0, 0] - 0.2) < 0.05 and G[0, 1] < 0.03 and G[1, 0] < 0.03


def test_mulberry32_reference_values():
    r = H.Mulberry32(42)
    # first outputs of the standard JavaScript mulberry32(42)
    assert [round(r.random(), 10) for _ in range(3)] == [0.6011037519, 0.4482905590, 0.8524657935]


def test_market_orders_merges_levels_and_breaks_ties():
    raw = {"t_us": np.array([10, 10, 10, 12, 12, 15], dtype=np.int64), "buy": np.array([1, 1, 0, 1, 1, 0], bool),
           "qty": np.ones(6, np.float32), "px": np.ones(6)}
    ev = market_orders(raw)
    assert ev["n_events"] == 4 and ev["n_tied"] == 2
    assert np.all(np.diff(ev["t_us"]) > 0)
    assert list(ev["levels"][np.argsort(ev["t_us"])]) in ([2, 1, 2, 1], [1, 2, 2, 1])


def test_omori_fit_on_a_power_law():
    lags = np.geomspace(1e-3, 100, 60)
    betas = np.geomspace(1e3, 1e-2, 12)
    # weights that make sum a_j b_j exp(-b_j s) close to s^-1.3 over the range
    target = (0.01 + lags) ** -1.3
    A = np.exp(-np.outer(lags, betas)) * betas
    a, *_ = np.linalg.lstsq(A / target[:, None], np.ones_like(lags), rcond=None)
    a = np.clip(a, 0, None)
    o = H.omori_fit(a, betas, lags)
    assert abs(o["theta"] - 0.3) < 0.15
