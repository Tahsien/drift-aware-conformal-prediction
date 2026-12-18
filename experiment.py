"""Drift-aware conformal prediction benchmark (revised).

Regenerates every number and figure in the revised manuscript:
  * synthetic prequential benchmark, 5 regimes x 30 seeds x 7 calibration rules
  * mean, SD and 95% CI across seeds; paired Wilcoxon tests (Dual vs ACI)
  * interval score (Gneiting & Raftery, 2007)
  * one-at-a-time sensitivity analysis
  * real stream: half-hourly electricity demand, England & Wales (Taylor, 2003),
    bundled with the pmdarima package (no download needed).

Usage:  python experiment.py   (writes CSVs and figures to ./results)
"""
import os, json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

ALPHA = 0.10
N_TRAIN, N_CAL, N_TEST = 400, 250, 1500
CHANGE = 600          # change point inside the test stream
BLOCK = 120
SEEDS = list(range(17, 47))  # 30 seeds (original draft: 17-24)
REGIMES = ["Stationary", "Abrupt variance", "Gradual variance", "Mean shift", "Variance decrease"]


# ---------------------------------------------------------------- data
def make_stream(regime, seed, d=8):
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_CAL + N_TEST
    cov = 0.5 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
    X = rng.multivariate_normal(np.zeros(d), cov, size=n)
    beta = rng.normal(0, 1, d)
    mu = X @ beta + 0.8 * np.sin(X[:, 0]) + 0.5 * X[:, 1] * X[:, 2] - 0.3 * X[:, 3] ** 2
    scale = np.full(n, 0.75)
    shift = np.zeros(n)
    t0 = N_TRAIN + N_CAL
    if regime == "Abrupt variance":
        scale[t0 + CHANGE:] = 1.90
    elif regime == "Gradual variance":
        scale[t0:] = np.linspace(0.75, 1.90, N_TEST)
    elif regime == "Mean shift":
        shift[t0 + CHANGE:] = 1.50
    elif regime == "Variance decrease":
        scale[: t0 + CHANGE] = 1.90
        scale[t0 + CHANGE:] = 0.75
    e = np.zeros(n)  # AR(1) innovations, rho = 0.3, unit marginal variance
    z = rng.normal(size=n)
    for i in range(1, n):
        e[i] = 0.3 * e[i - 1] + np.sqrt(1 - 0.09) * z[i]
    y = mu + shift + scale * e
    return X, y


def fit_scores(X, y, n_train, n_cal):
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[:n_train], y[:n_train])
    pred = model.predict(X[n_train:])
    return pred, np.abs(y[n_train:] - pred), y[n_train:]


# ---------------------------------------------------------------- calibration rules
def q_order(h, a):
    n = len(h)
    k = min(n, int(np.ceil((n + 1) * (1 - a))))
    return np.partition(h, k - 1)[k - 1]


def run_methods(scores, n_cal, cfg=None):
    """scores: calibration scores followed by test scores. Returns dict of half-widths."""
    c = dict(thr=2.75, a_len=45, b_len=180, w_short=60, w_long=240, eta=0.008, qt_gamma=0.05)
    if cfg:
        c.update(cfg)
    T = len(scores) - n_cal
    q = {m: np.zeros(T) for m in ["Fixed", "Rolling-60", "Rolling-240", "ACI", "QT", "Dual", "Dual-2S"]}
    alarm = {"Dual": np.zeros(T, bool), "Dual-2S": np.zeros(T, bool)}
    q_fixed = q_order(scores[:n_cal], ALPHA)
    a_t = ALPHA
    q_qt = q_fixed
    for t in range(T):
        i = n_cal + t                       # index of current (unrevealed) score
        past = scores[:i]
        q["Fixed"][t] = q_fixed
        q["Rolling-60"][t] = q_order(past[-60:], ALPHA)
        q["Rolling-240"][t] = q_order(past[-240:], ALPHA)
        q["ACI"][t] = q_order(past[-240:], a_t)
        q["QT"][t] = q_qt
        A = past[-c["a_len"]:]
        B = past[-(c["a_len"] + c["b_len"]):-c["a_len"]]
        Z = (A.mean() - B.mean()) / (np.sqrt(A.var(ddof=1) / len(A) + B.var(ddof=1) / len(B)) + 1e-8)
        for m, fire in (("Dual", Z > c["thr"]), ("Dual-2S", abs(Z) > c["thr"])):
            alarm[m][t] = fire
            W = c["w_short"] if fire else c["w_long"]
            q[m][t] = q_order(past[-W:], ALPHA)
        # reveal outcome, then update adaptive states
        s = scores[i]
        err_aci = float(s > q["ACI"][t])
        a_t = float(np.clip(a_t + c["eta"] * (ALPHA - err_aci), 0.01, 0.40))
        err_qt = float(s > q_qt)
        q_qt = q_qt + c["qt_gamma"] * past[-240:].max() * (err_qt - ALPHA)
        q_qt = max(q_qt, 0.0)
    return q, alarm


def metrics(q, s_test, alarm=None):
    cov = s_test <= q
    nb = len(cov) // BLOCK
    worst = min(cov[b * BLOCK:(b + 1) * BLOCK].mean() for b in range(nb))
    miss = np.maximum(s_test - q, 0)   # distance outside symmetric interval
    iscore = 2 * q + (2 / ALPHA) * miss
    return dict(coverage=cov.mean() * 100, width=(2 * q).mean(), worst=worst * 100,
                iscore=iscore.mean(), alarm=(alarm.mean() * 100 if alarm is not None else np.nan))


# ---------------------------------------------------------------- synthetic benchmark
def synthetic(cfg=None, seeds=SEEDS, regimes=REGIMES):
    rows = []
    for reg in regimes:
        for sd in seeds:
            X, y = make_stream(reg, sd)
            _, sc, _ = fit_scores(X, y, N_TRAIN, N_CAL)
            q, alarm = run_methods(sc, N_CAL, cfg)
            st = sc[N_CAL:]
            for m in q:
                r = metrics(q[m], st, alarm.get(m))
                r.update(regime=reg, seed=sd, method=m)
                rows.append(r)
    return pd.DataFrame(rows)


def summarise(df):
    g = df.groupby(["regime", "method"])
    out = []
    for (reg, m), d in g:
        r = dict(regime=reg, method=m, n=len(d))
        for k in ["coverage", "width", "worst", "iscore", "alarm"]:
            x = d[k].values
            r[k + "_mean"] = x.mean(); r[k + "_sd"] = x.std(ddof=1)
            h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            r[k + "_ci"] = h
        out.append(r)
    return pd.DataFrame(out)


def paired_tests(df):
    rows = []
    for reg in REGIMES:
        for a, b in [("Dual", "ACI"), ("Dual-2S", "ACI"), ("Dual", "Rolling-60"), ("QT", "ACI")]:
            for k in ["coverage", "worst", "iscore"]:
                xa = df[(df.regime == reg) & (df.method == a)].sort_values("seed")[k].values
                xb = df[(df.regime == reg) & (df.method == b)].sort_values("seed")[k].values
                diff = xa - xb
                p = stats.wilcoxon(xa, xb).pvalue if np.any(diff != 0) else 1.0
                rows.append(dict(regime=reg, a=a, b=b, metric=k, mean_diff=diff.mean(), p=p))
    t = pd.DataFrame(rows)
    # Holm correction within each comparison family
    t["p_holm"] = np.nan
    for key, d in t.groupby(["a", "b", "metric"]):
        order = d.p.sort_values().index
        m = len(order); prev = 0
        for j, ix in enumerate(order):
            adj = min(1.0, max(prev, (m - j) * t.loc[ix, "p"])); t.loc[ix, "p_holm"] = adj; prev = adj
    return t


def sensitivity():
    grid = [("thr", [2.0, 2.75, 3.5]), ("w_short", [30, 60, 120]), ("a_len", [30, 45, 90]),
            ("eta", [0.002, 0.008, 0.02]), ("qt_gamma", [0.02, 0.05, 0.10])]
    rows = []
    for name, vals in grid:
        for v in vals:
            d = synthetic({name: v}, seeds=SEEDS[:15], regimes=["Abrupt variance", "Gradual variance"])
            meth = {"eta": "ACI", "qt_gamma": "QT"}.get(name, "Dual")
            d = d[d.method == meth]
            for reg, dd in d.groupby("regime"):
                rows.append(dict(param=name, value=v, method=meth, regime=reg,
                                 coverage=dd.coverage.mean(), worst=dd.worst.mean(),
                                 width=dd.width.mean(), iscore=dd.iscore.mean(), alarm=dd.alarm.mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- real stream
def real_stream():
    from pmdarima.datasets import load_taylor
    y = np.asarray(load_taylor(), float) / 1000.0      # GW
    n = len(y); t = np.arange(n)
    hod = t % 48; dow = (t // 48) % 7
    F = [np.sin(2 * np.pi * hod / 48), np.cos(2 * np.pi * hod / 48),
         np.sin(4 * np.pi * hod / 48), np.cos(4 * np.pi * hod / 48)]
    F += [(dow == k).astype(float) for k in range(6)]
    lag48 = np.r_[np.full(48, np.nan), y[:-48]]
    lag336 = np.r_[np.full(336, np.nan), y[:-336]]
    X = np.column_stack(F + [lag48, lag336])[336:]
    yy = y[336:]
    n_train, n_cal = 1008, 336                          # 3 weeks train, 1 week calibration
    _, sc, _ = fit_scores(X, yy, n_train, n_cal)
    q, alarm = run_methods(sc, n_cal)
    st = sc[n_cal:]
    rows = []
    for m in q:
        r = metrics(q[m], st, alarm.get(m)); r["method"] = m; rows.append(r)
    # moving-block bootstrap CI for coverage and interval score (block = 1 day)
    rng = np.random.default_rng(0); L = 48; nb = len(st) // L
    for r in rows:
        m = r["method"]; cov = (st <= q[m]).astype(float)
        isc = 2 * q[m] + (2 / ALPHA) * np.maximum(st - q[m], 0)
        bc, bi = [], []
        for _ in range(2000):
            starts = rng.integers(0, len(st) - L, nb)
            idx = (starts[:, None] + np.arange(L)).ravel()
            bc.append(cov[idx].mean() * 100); bi.append(isc[idx].mean())
        r["cov_lo"], r["cov_hi"] = np.percentile(bc, [2.5, 97.5])
        r["is_lo"], r["is_hi"] = np.percentile(bi, [2.5, 97.5])
    return pd.DataFrame(rows), dict(n_test=len(st), q=q, st=st)


# ---------------------------------------------------------------- figures
def figures(summ, real_info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    meths = ["Fixed", "Rolling-60", "Rolling-240", "ACI", "QT", "Dual", "Dual-2S"]
    cols = ["#7f7f7f", "#9ecae1", "#3182bd", "#d95f02", "#7570b3", "#1b9e77", "#66a61e"]
    regs = ["Stationary", "Abrupt\nvariance", "Gradual\nvariance", "Mean\nshift", "Variance\ndecrease"]
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.0), sharex=True)
    x = np.arange(len(REGIMES)); w = 0.12
    for j, m in enumerate(meths):
        d = summ[summ.method == m].set_index("regime").loc[REGIMES]
        ax[0].bar(x + (j - 3) * w, d.coverage_mean, w, yerr=d.coverage_sd, color=cols[j], label=m,
                  error_kw=dict(lw=0.5, capsize=1))
        ax[1].bar(x + (j - 3) * w, d.iscore_mean, w, yerr=d.iscore_sd, color=cols[j], error_kw=dict(lw=0.5, capsize=1))
    ax[0].axhline(90, ls="--", c="k", lw=0.7); ax[0].set_ylim(45, 100); ax[0].set_ylabel("Coverage (%)")
    ax[1].set_ylabel("Interval score (lower better)")
    ax[1].set_xticks(x); ax[1].set_xticklabels(regs, fontsize=7)
    ax[0].legend(ncol=4, fontsize=6, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "fig1.png"), dpi=400); plt.close(fig)

    # Fig 2: one abrupt-variance stream
    X, y = make_stream("Abrupt variance", SEEDS[0])
    _, sc, _ = fit_scores(X, y, N_TRAIN, N_CAL)
    q, alarm = run_methods(sc, N_CAL); st = sc[N_CAL:]
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 2.35), sharex=True)
    k = 100
    for m, cc in zip(["Fixed", "Rolling-60", "ACI", "QT", "Dual"], ["#7f7f7f", "#9ecae1", "#d95f02", "#7570b3", "#1b9e77"]):
        rc = pd.Series((st <= q[m]).astype(float)).rolling(k).mean() * 100
        ax[0].plot(rc, lw=0.8, c=cc, label=m); ax[1].plot(2 * q[m], lw=0.8, c=cc)
    for a in ax: a.axvline(CHANGE, ls="--", c="k", lw=0.6)
    ax[0].axhline(90, ls=":", c="k", lw=0.6)
    ax[0].set_ylabel(f"Rolling coverage\n({k} events, %)"); ax[1].set_ylabel("Interval width")
    ax[1].set_xlabel("Test event index"); ax[0].legend(ncol=5, fontsize=6, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "fig2.png"), dpi=400); plt.close(fig)

    # Fig 3: real stream rolling coverage
    q, st = real_info["q"], real_info["st"]
    fig, ax = plt.subplots(figsize=(3.45, 1.6))
    for m, cc in zip(["Fixed", "Rolling-60", "ACI", "QT", "Dual"], ["#7f7f7f", "#9ecae1", "#d95f02", "#7570b3", "#1b9e77"]):
        rc = pd.Series((st <= q[m]).astype(float)).rolling(336).mean() * 100
        ax.plot(np.arange(len(rc)) / 48, rc, lw=0.8, c=cc, label=m)
    ax.axhline(90, ls=":", c="k", lw=0.6); ax.set_xlabel("Test day"); ax.set_ylabel("7-day rolling\ncoverage (%)")
    ax.legend(ncol=5, fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0),
              handlelength=1.4, columnspacing=0.9)
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "fig3.png"), dpi=400); plt.close(fig)


if __name__ == "__main__":
    df = synthetic(); df.to_csv(os.path.join(OUT, "per_seed.csv"), index=False)
    summ = summarise(df); summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    tests = paired_tests(df); tests.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False)
    sens = sensitivity(); sens.to_csv(os.path.join(OUT, "sensitivity.csv"), index=False)
    real, info = real_stream(); real.to_csv(os.path.join(OUT, "real_stream.csv"), index=False)
    json.dump({"real_n_test": info["n_test"]}, open(os.path.join(OUT, "meta.json"), "w"))
    figures(summ, info)
    print("done")
