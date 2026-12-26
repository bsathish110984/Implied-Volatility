"""Implied volatility: the market's price of future movement.

Three simulated teaching cases (synthetic data, zero interest rate, no dividends):
 1. An option price and a volatility are the same information: invert Black-Scholes to get it.
 2. Solving for implied volatility: Newton's method is fast but can fail, bisection is slow but safe.
 3. What implied volatility means in P&L: a delta-hedged option earns roughly the gap between
    realised and implied volatility.

Run:  python implied_vol_sim.py
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
S0, K0, T0 = 100.0, 100.0, 21 / 252          # spot, strike, one month of trading days
SIGMA_IMPLIED = 0.20
N_PATHS = 5_000

SQRT2 = math.sqrt(2.0)
erf_v = np.vectorize(math.erf)
def ncdf(x): return 0.5 * (1.0 + erf_v(np.asarray(x) / SQRT2))
def npdf(x): return np.exp(-0.5 * np.asarray(x) ** 2) / math.sqrt(2 * math.pi)

def bs_call(S, K, T, sigma):
    sigma = np.maximum(sigma, 1e-12)
    d1 = (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * ncdf(d1) - K * ncdf(d2)

def bs_delta(S, K, T, sigma):
    d1 = (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
    return ncdf(d1)

def bs_vega(S, K, T, sigma):
    """Price change per 1.00 (=100 vol points) change in volatility."""
    d1 = (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
    return S * npdf(d1) * math.sqrt(T)

# ---------- Solvers ----------------------------------------------------------
def iv_newton(price, K, start=0.50, tol=1e-8, max_iter=50):
    """Newton-Raphson on volatility. Returns (sigma, iterations, converged, error trace)."""
    s, trace = start, []
    for i in range(1, max_iter + 1):
        err = float(bs_call(S0, K, T0, s)) - price
        trace.append(abs(err))
        if abs(err) < tol:
            return s, i, True, trace
        v = float(bs_vega(S0, K, T0, s))
        if v < 1e-12:
            return s, i, False, trace
        s = s - err / v
        if not (1e-4 < s < 5.0):
            return s, i, False, trace
    return s, max_iter, False, trace

def iv_bisect(price, K, lo=1e-4, hi=5.0, tol=1e-8):
    trace = []
    for i in range(1, 200):
        mid = 0.5 * (lo + hi)
        err = float(bs_call(S0, K, T0, mid)) - price
        trace.append(abs(err))
        if abs(err) < tol:
            return mid, i, True, trace
        lo, hi = (mid, hi) if err < 0 else (lo, mid)
    return mid, 200, False, trace

def iv_hybrid(price, K, tol=1e-8):
    """Newton steps kept inside a bracket; bisection when Newton leaves it. Safe and fast."""
    lo, hi, s = 1e-4, 5.0, 0.30
    for i in range(1, 200):
        err = float(bs_call(S0, K, T0, s)) - price
        if abs(err) < tol:
            return s, i, True
        lo, hi = (s, hi) if err < 0 else (lo, s)
        v = float(bs_vega(S0, K, T0, s))
        s_new = s - err / v if v > 1e-12 else None
        s = s_new if (s_new is not None and lo < s_new < hi) else 0.5 * (lo + hi)
    return s, 200, False

def main():
    rng = np.random.default_rng(SEED)

    # ---- Case 1: price <-> volatility ------------------------------------
    p = float(bs_call(S0, K0, T0, SIGMA_IMPLIED))
    vega_pt = float(bs_vega(S0, K0, T0, SIGMA_IMPLIED)) / 100
    print("CASE 1: at-the-money call, 1 month, spot 100, strike 100, zero rates")
    print(f"  price at 20% volatility: {p:.4f}")
    print(f"  vega per volatility point: {vega_pt:.4f}  ({vega_pt / p:.1%} of the price)")
    for s in (0.10, 0.15, 0.20, 0.30, 0.40):
        print(f"  volatility {s:.0%} -> price {float(bs_call(S0, K0, T0, s)):.3f}")
    sol, it, ok, _ = iv_bisect(p, K0)
    print(f"  invert the price {p:.4f}: implied volatility {sol:.4%} in {it} bisection steps")

    # ---- Case 2: solver behaviour ----------------------------------------
    print("\nCASE 2: solving for implied volatility (true volatility 20%) with different starting guesses")
    _, in_, ok_n, tr_n = iv_newton(p, K0)
    _, ib_, ok_b, tr_b = iv_bisect(p, K0)
    print(f"  at the money, Newton from 50%: {in_} iterations; bisection: {ib_} iterations")
    strikes = [K for K in np.linspace(80, 135, 56) if float(bs_call(S0, K, T0, SIGMA_IMPLIED)) >= 1e-7]
    prices = [float(bs_call(S0, K, T0, SIGMA_IMPLIED)) for K in strikes]
    print(f"  across {len(strikes)} strikes from {strikes[0]:.0f} to {strikes[-1]:.0f} (option prices above 1e-7), by starting guess:")
    print("    start   Newton converged   bisection converged   hybrid converged")
    results = {}
    for start in (0.05, 0.10, 0.30, 0.50, 1.00, 2.00):
        n_ok = sum(iv_newton(pr, K, start=start)[2] for K, pr in zip(strikes, prices))
        results[start] = n_ok
        print(f"    {start:>4.0%}   {n_ok:>3} of {len(strikes)}")
    bis = sum(iv_bisect(pr, K)[2] for K, pr in zip(strikes, prices))
    hyb = [iv_hybrid(pr, K) for K, pr in zip(strikes, prices)]
    print(f"  bisection (any start): {bis} of {len(strikes)}, median iterations "
          f"{np.median([iv_bisect(pr, K)[1] for K, pr in zip(strikes, prices)]):.0f}")
    print(f"  hybrid: {sum(h[2] for h in hyb)} of {len(strikes)}, median iterations {np.median([h[1] for h in hyb]):.0f}, "
          f"max {max(h[1] for h in hyb)}")
    for K in (115, 125):
        pr = float(bs_call(S0, K, T0, SIGMA_IMPLIED))
        a_ = iv_newton(pr, K, start=0.05)
        print(f"  strike {K}: price {pr:.5f}, vega per point {float(bs_vega(S0, K, T0, SIGMA_IMPLIED))/100:.5f}, "
              f"Newton from 5%: {'converged' if a_[2] else 'FAILED'} after {a_[1]} iterations")

    # ---- Case 3: hedged P&L vs realised - implied -----------------------
    steps = 21
    dt = T0 / steps
    true_vol = SIGMA_IMPLIED * np.exp(rng.normal(-0.5 * 0.3 ** 2, 0.3, N_PATHS))   # realised volatility varies by path
    z = rng.standard_normal((N_PATHS, steps))
    logret = -0.5 * true_vol[:, None] ** 2 * dt + true_vol[:, None] * math.sqrt(dt) * z
    S = S0 * np.exp(np.concatenate([np.zeros((N_PATHS, 1)), np.cumsum(logret, axis=1)], axis=1))
    realised = logret.std(axis=1, ddof=1) / math.sqrt(dt)
    pnl = np.zeros(N_PATHS)
    for t in range(steps):
        tau = T0 - t * dt
        delta = bs_delta(S[:, t], K0, tau, SIGMA_IMPLIED)
        pnl -= delta * (S[:, t + 1] - S[:, t])
    pnl += np.maximum(S[:, -1] - K0, 0.0) - p            # long the call, bought at the 20% implied price
    gap = (realised - SIGMA_IMPLIED) * 100                # in volatility points
    slope, intercept = np.polyfit(gap, pnl, 1)
    r2 = float(np.corrcoef(gap, pnl)[0, 1] ** 2)
    print(f"\nCASE 3: buy the 20%-volatility call, hedge delta daily for a month ({N_PATHS:,} paths)")
    print(f"  mean realised volatility {realised.mean():.1%}  (median {np.median(realised):.1%})")
    print(f"  mean hedged P&L {pnl.mean():+.4f} per option ({pnl.mean() / p:+.1%} of premium)")
    print(f"  fitted P&L per volatility point of (realised - implied): {slope:.4f}   (vega per point {vega_pt:.4f})")
    print(f"  R-squared of P&L on the volatility gap: {r2:.2f}")
    for lo_, hi_ in ((-100, -3), (-3, 3), (3, 100)):
        m = (gap >= lo_) & (gap < hi_)
        print(f"  gap {lo_:>4} to {hi_:>3} points: {m.mean():5.1%} of paths, mean P&L {pnl[m].mean():+.3f}, "
              f"share of paths that make money {(pnl[m] > 0).mean():.0%}")
    note = f"Newton from a 5% start converges\non only {results[0.05]} of {len(strikes)} strikes"
    plot(p, tr_n, tr_b, gap, pnl, slope, intercept, r2, note)

def plot(p, tr_n, tr_b, gap, pnl, slope, intercept, r2, note):
    BG, INK, MUTED = "#0B1220", "#F4F6FB", "#A9B6CF"
    BLUE, ORANGE, GREEN = "#3987e5", "#d95926", "#199e70"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    fig.suptitle("Implied volatility: the market's price of future movement (simulated, synthetic data)",
                 fontsize=15, fontweight="bold", y=1.0)

    sg = np.linspace(0.02, 0.60, 200)
    ax[0].plot(sg * 100, bs_call(S0, K0, T0, sg), color=BLUE, lw=2.8)
    ax[0].scatter([20], [p], color=ORANGE, s=70, zorder=3)
    ax[0].plot([0, 20], [p, p], color=MUTED, ls=":", lw=1.3); ax[0].plot([20, 20], [0, p], color=MUTED, ls=":", lw=1.3)
    ax[0].annotate(f"price {p:.2f}  <->  volatility 20%", (20, p), textcoords="offset points", xytext=(14, -26), color=INK)
    ax[0].set_xlim(0, 60); ax[0].set_ylim(0, None)
    ax[0].set_xlabel("Volatility (%)"); ax[0].set_ylabel("Price of the 1-month at-the-money call")
    ax[0].set_title("A price and a volatility are the same thing", color=INK, loc="left", fontsize=12)

    ax[1].semilogy(range(1, len(tr_n) + 1), tr_n, "o-", color=ORANGE, lw=2.3, ms=6, label=f"Newton ({len(tr_n)} steps)")
    ax[1].semilogy(range(1, len(tr_b) + 1), tr_b, "o-", color=BLUE, lw=2.3, ms=4, label=f"Bisection ({len(tr_b)} steps)")
    ax[1].axhline(1e-8, color=MUTED, ls="--", lw=1)
    ax[1].text(len(tr_b) * 0.55, 2.5e-8, "tolerance", color=MUTED, fontsize=10)
    ax[1].text(0.97, 0.50, note + "\n(bisection: all of them)", transform=ax[1].transAxes, ha="right", color=INK, fontsize=10)
    ax[1].set_xlabel("Iteration"); ax[1].set_ylabel("Price error (log scale)")
    ax[1].set_title("Solving for it: fast vs safe", color=INK, loc="left")
    ax[1].legend(frameon=False, loc="upper right")

    ax[2].scatter(gap, pnl, s=6, alpha=.30, color=BLUE, linewidths=0)
    xx = np.linspace(gap.min(), gap.max(), 50)
    ax[2].plot(xx, slope * xx + intercept, color=ORANGE, lw=2.5)
    ax[2].axhline(0, color=MUTED, lw=1); ax[2].axvline(0, color=MUTED, lw=1)
    ax[2].text(0.03, 0.95, f"R² = {r2:.2f}\n≈ {slope:.2f} per volatility point", transform=ax[2].transAxes, va="top", color=INK)
    ax[2].set_xlabel("Realised minus implied volatility (points)")
    ax[2].set_ylabel("Delta-hedged P&L per option")
    ax[2].set_title("You earn the gap", color=INK, loc="left")

    for a in ax:
        for s in ("top", "right"): a.spines[s].set_visible(False)
        a.grid(color=MUTED, alpha=.15)
    fig.text(0.01, -0.02, f"Spot 100, strike 100, 21 trading days, zero rates and dividends. Right: {N_PATHS:,} simulated months, "
             "daily delta hedging at the implied volatility, seed 42. Education only.", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig("implied_volatility.png", dpi=160, bbox_inches="tight", facecolor=BG)

if __name__ == "__main__":
    main()
