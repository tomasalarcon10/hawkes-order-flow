"""Charts (PNG and interactive HTML in outputs/) and the dashboard (dashboard.html).

    python src/charts.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
M = json.load(open(OUT / "metrics.json"))
W = M["windows"]
SYMS = [s for s in M["meta"]["symbols"] if any(r["symbol"] == s for r in W)]
DAYS = [d for d in M["meta"]["days"] if any(r["day"] == d for r in W)]
INK, MUTED, GRID = "#1F2430", "#5B6475", "#E3E7EE"
SC = {"BTCUSDT": "#D9822B", "ETHUSDT": "#2A6FDB"}
MC = {"poisson": "#B3412E", "exp": "#7A4FA0", "multi": "#00798C"}
MN = {"poisson": "Poisson (no memory)", "exp": "Hawkes, one exponential", "multi": "Hawkes, multi-exponential (0.1 ms to 100 s)"}
BUY, SELL = "#00798C", "#B3412E"


def style(fig, title, h=560, w=1100):
    fig.update_layout(title=dict(text=title, x=0.02, font=dict(size=19, color=INK)), height=h, width=w,
                      paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=70, r=30, t=85, b=60),
                      font=dict(family="Calibri, Arial", color=MUTED, size=12), legend=dict(orientation="h", y=-0.14, x=0.02))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#C9CED8")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#9AA3B2")
    return fig


def save(fig, name):
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    fig.write_image(OUT / f"{name}.png", scale=2)


def rows(sym):
    return [r for r in W if r["symbol"] == sym]


def branching_timeline():
    fig = make_subplots(rows=len(SYMS), cols=1, shared_xaxes=True, subplot_titles=SYMS, vertical_spacing=0.08)
    for i, s in enumerate(SYMS):
        R = rows(s)
        x = [f"{r['day']} {r['hour']:02d}:00" for r in R]
        fig.add_trace(go.Scatter(x=x, y=[r["multi"]["n"] for r in R], name="Branching ratio, multi-exponential kernel",
                                 line=dict(color=MC["multi"], width=2), showlegend=i == 0), i + 1, 1)
        fig.add_trace(go.Scatter(x=x, y=[r["exp"]["n"] for r in R], name="Branching ratio, one exponential",
                                 line=dict(color=MC["exp"], width=1.5, dash="dot"), showlegend=i == 0), i + 1, 1)
        fig.update_yaxes(title_text="Branching ratio n", range=[0, 1.05], row=i + 1, col=1)
    fig.add_hline(y=1, line=dict(color=INK, dash="dash", width=1))
    style(fig, "Branching ratio for every hour: most market orders are triggered by earlier market orders", h=760, w=1400)
    save(fig, "01_branching_ratio_by_hour")


def surface3d():
    fig = make_subplots(rows=1, cols=len(SYMS), specs=[[{"type": "scene"}] * len(SYMS)], subplot_titles=SYMS, horizontal_spacing=0.02)
    for i, s in enumerate(SYMS):
        Z = [[next((r["multi"]["n"] for r in W if r["symbol"] == s and r["day"] == d and r["hour"] == h), np.nan) for h in range(24)] for d in DAYS]
        fig.add_trace(go.Surface(x=list(range(24)), y=list(range(len(DAYS))), z=Z, cmin=0.5, cmax=1.0, showscale=i == len(SYMS) - 1,
                                 colorscale=[[0, "#F4F1EC"], [0.5, "#5FA8D3"], [1, "#0B3C5D"]], colorbar=dict(title="n", len=0.7),
                                 hovertemplate=f"{s}<br>%{{x}}:00 UTC<br>day %{{y}}<br>n = %{{z:.3f}}<extra></extra>"), 1, i + 1)
        fig.update_scenes(dict(xaxis_title="Hour (UTC)", yaxis=dict(title="Day", tickvals=list(range(len(DAYS))), ticktext=[d[5:] for d in DAYS]),
                               zaxis=dict(title="Branching ratio", range=[0.4, 1.0]), camera=dict(eye=dict(x=1.6, y=-1.5, z=0.8))),
                          row=1, col=i + 1)
    style(fig, "Branching ratio over day and hour: close to critical almost everywhere", h=650, w=1400)
    save(fig, "02_branching_surface_3d")


def kernels():
    lags = np.array(M["meta"]["lags"])
    fig = go.Figure()
    for s in SYMS:
        K = np.array([r["kernel"] for r in rows(s)])
        med = np.median(K, axis=0)
        fig.add_trace(go.Scatter(x=lags, y=med, name=f"{s}: fitted kernel, median of hourly fits", line=dict(color=SC[s], width=3)))
        th = M["summary"][s]["omori_median_kernel"]["theta"]
        fig.add_trace(go.Scatter(x=lags, y=np.percentile(K, 90, axis=0), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=lags, y=np.percentile(K, 10, axis=0), fill="tonexty", line=dict(width=0), hoverinfo="skip",
                                 fillcolor="rgba(217,130,43,0.15)" if s == "BTCUSDT" else "rgba(42,111,219,0.15)", name=f"{s}: 10th to 90th percentile"))
        ref = med[np.argmin(abs(lags - 0.01))] * (lags / 0.01) ** (-(1 + th))
        fig.add_trace(go.Scatter(x=lags, y=ref, name=f"{s}: Omori-type power law, exponent 1 + {th:.2f}", line=dict(color=SC[s], dash="dot", width=1.5)))
    fig.update_xaxes(type="log", title_text="Time since a market order (seconds, log scale)")
    fig.update_yaxes(type="log", title_text="Extra intensity per event, phi(t) (orders per second, log scale)", range=[-6, 4])
    style(fig, "How long a market order keeps triggering others: a memory kernel that decays like aftershocks, from milliseconds to minutes", h=620)
    save(fig, "03_kernel_loglog")


def ogata():
    sc = M["showcase"]
    r = next(x for x in W if x["symbol"] == sc["symbol"] and x["day"] == sc["day"] and x["hour"] == sc["hour"])
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"QQ plot, {sc['symbol']} {sc['day']} {sc['hour']:02d}:00 UTC ({r['events']:,} orders)",
                                                        "KS distance in every hourly window (lower is better)"], horizontal_spacing=0.1)
    for m in ("poisson", "exp", "multi"):
        q = r["qq"][m]
        fig.add_trace(go.Scatter(x=q["theoretical"], y=q["empirical"], mode="markers", name=MN[m], marker=dict(color=MC[m], size=7)), 1, 1)
        fig.add_trace(go.Box(y=[x["ogata"][m]["ks_D"] for x in W], name=MN[m].split(" (")[0].replace("Hawkes, ", ""), marker_color=MC[m],
                             showlegend=False, boxpoints="outliers"), 1, 2)
    mx = max(r["qq"]["multi"]["theoretical"])
    fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=INK, dash="dash"), name="Perfect fit: Exp(1)"), 1, 1)
    fig.update_xaxes(title_text="Exp(1) quantile", row=1, col=1)
    fig.update_yaxes(title_text="Rescaled inter-event time quantile", row=1, col=1)
    fig.update_yaxes(type="log", title_text="Kolmogorov-Smirnov D", row=1, col=2)
    style(fig, "Ogata residual test: rescaled by the right model, the time between orders should look like pure Exp(1) noise", h=600, w=1400)
    save(fig, "04_ogata_test")


def cross_excitation():
    fig = make_subplots(rows=1, cols=len(SYMS), subplot_titles=SYMS, horizontal_spacing=0.12)
    for i, s in enumerate(SYMS):
        G = np.median(np.array([r["bivariate"]["branching_matrix"] for r in rows(s)]), axis=0)
        fig.add_trace(go.Heatmap(z=G, x=["from a sell", "from a buy"], y=["sells triggered", "buys triggered"], zmin=0, zmax=0.6,
                                 colorscale=[[0, "#F4F1EC"], [1, "#0B3C5D"]], showscale=i == len(SYMS) - 1, colorbar=dict(title="children per event"),
                                 text=[[f"{v:.3f}" for v in row] for row in G], texttemplate="%{text}", textfont=dict(size=16)), 1, i + 1)
    style(fig, "Who triggers whom: buys mostly trigger buys and sells trigger sells (median of the hourly bivariate fits)", h=480, w=1200)
    save(fig, "05_buy_sell_branching_matrix")


def showcase():
    sc = M["showcase"]
    t, buy = np.array(sc["t"]), np.array(sc["buy"])
    rate = sc["events_hour"] / 3600
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.25, 0.75], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=t[buy == 1], y=np.ones((buy == 1).sum()), mode="markers", marker=dict(symbol="line-ns-open", size=14, color=BUY), name="Buy market order"), 1, 1)
    fig.add_trace(go.Scatter(x=t[buy == 0], y=np.zeros((buy == 0).sum()), mode="markers", marker=dict(symbol="line-ns-open", size=14, color=SELL), name="Sell market order"), 1, 1)
    fig.add_trace(go.Scatter(x=sc["grid"], y=sc["lambda"], name="Fitted Hawkes intensity", line=dict(color=MC["multi"], width=1.2)), 2, 1)
    fig.add_trace(go.Scatter(x=[0, 120], y=[rate, rate], name="Poisson: the hour's average rate", line=dict(color=MC["poisson"], dash="dash")), 2, 1)
    fig.add_trace(go.Scatter(x=[0, 120], y=[sc["mu"], sc["mu"]], name="Hawkes baseline mu (exogenous orders)", line=dict(color=INK, dash="dot")), 2, 1)
    fig.update_yaxes(showticklabels=False, range=[-0.6, 1.6], row=1, col=1)
    fig.update_yaxes(type="log", title_text="Orders per second (log scale)", row=2, col=1)
    fig.update_xaxes(title_text=f"Seconds after {sc['start_s']:.0f} s into {sc['day']} {sc['hour']:02d}:00 UTC", row=2, col=1)
    style(fig, f"Two minutes of {sc['symbol']} market orders in a typical hour: each burst lifts the intensity far above the average, then it relaxes", h=650, w=1400)
    save(fig, "06_intensity_two_minutes")


def window_bias():
    fig = go.Figure()
    for s in SYMS:
        D = [d for d in M["day_fits"] if d["symbol"] == s]
        hourly = [np.median([r["multi"]["n"] for r in W if r["symbol"] == s and r["day"] == d["day"]]) for d in D]
        fig.add_trace(go.Scatter(x=[d["day"] for d in D], y=hourly, name=f"{s}: median of 24 one-hour fits", mode="lines+markers", line=dict(color=SC[s], width=2)))
        fig.add_trace(go.Scatter(x=[d["day"] for d in D], y=[d["n"] for d in D], name=f"{s}: one 24-hour fit", mode="lines+markers",
                                 line=dict(color=SC[s], width=2, dash="dash"), marker=dict(symbol="diamond")))
    fig.update_yaxes(title_text="Branching ratio n")
    style(fig, "Fit a whole day at once and the intraday swing in activity is mistaken for self-excitation", h=520)
    save(fig, "07_window_length_bias")


def dashboard():
    keep = []
    for r in W:
        keep.append({"symbol": r["symbol"], "day": r["day"], "hour": r["hour"], "events": r["events"], "rate": r["rate"],
                     "buy_share": r["buy_share"], "exp": {k: r["exp"][k] for k in ("mu", "a", "beta", "n", "half_life_s")},
                     "multi": {"mu": r["multi"]["mu"], "a": r["multi"]["a"], "n": r["multi"]["n"]},
                     "G": r["bivariate"]["branching_matrix"], "rho": r["bivariate"]["spectral_radius"],
                     "ks": {m: r["ogata"][m]["ks_D"] for m in ("poisson", "exp", "multi")},
                     "ksp": {m: r["ogata"][m]["ks_p"] for m in ("poisson", "exp", "multi")},
                     "lr": r["lr_exp_vs_poisson"], "theta": r["omori"]["theta"],
                     "qq": {m: [[round(x, 5) for x in r["qq"][m]["theoretical"][::2]], [round(x, 5) for x in r["qq"][m]["empirical"][::2]]] for m in ("poisson", "exp", "multi")}})
    sc = M["showcase"]
    cfg = {"windows": keep, "symbols": SYMS, "days": DAYS, "betas": M["windows"][0]["multi"]["betas"], "lags": M["meta"]["lags"],
           "showcase": {k: sc[k] for k in ("symbol", "day", "hour", "start_s", "t", "buy", "state0", "mu", "a", "betas", "events_hour")}}
    html = (ROOT / "src" / "dashboard_template.html").read_text().replace("/*CFG*/{}", json.dumps(cfg, separators=(",", ":")))
    (ROOT / "dashboard.html").write_text(html)


if __name__ == "__main__":
    branching_timeline()
    surface3d()
    kernels()
    ogata()
    cross_excitation()
    showcase()
    window_bias()
    dashboard()
