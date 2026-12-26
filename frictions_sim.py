"""Follow-up: does the hedged-option relationship survive real-world frictions?

Extends implied_vol_sim.py (Case 3). Buy the one-month at-the-money call at 20% implied volatility and
delta-hedge it, now with: fewer hedges, price jumps, and transaction costs. We measure how the link between
hedged P&L and (realised minus implied) volatility degrades, and how large an edge is needed to cover costs.

This does NOT test whether a GARCH (or any) forecast has an edge. It measures the hurdle such a forecast
would have to clear. All data is synthetic. Cost levels are assumptions, not market quotes.

Run:  python frictions_sim.py        (needs implied_vol_sim.py in the same folder)
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import implied_vol_sim as iv

S0, K0, T0, SI = iv.S0, iv.K0, iv.T0, iv.SIGMA_IMPLIED
PREMIUM = float(iv.bs_call(S0, K0, T0, SI))
VEGA_PT = float(iv.bs_vega(S0, K0, T0, SI)) / 100      # price change per volatility point
N = 5_000
DAYS = 21
LAM, MJ, SJ = 4.0, -0.02, 0.04                          # jumps per year, mean and sd of the jump size

def run(hedges=DAYS, jumps=False, stock_cost_bp=0.0, opt_halfspread_pts=0.0, seed=42):
    rng = np.random.default_rng(seed)
    dt = T0 / DAYS
    jump_var = LAM * (MJ ** 2 + SJ ** 2) if jumps else 0.0
    diff_vol = math.sqrt(SI ** 2 - jump_var)             # total expected variance stays equal to implied
    vol = diff_vol * np.exp(rng.normal(-0.5 * 0.3 ** 2, 0.3, N))
    z = rng.standard_normal((N, DAYS))
    lr = -0.5 * vol[:, None] ** 2 * dt + vol[:, None] * math.sqrt(dt) * z
    if jumps:
        k = rng.poisson(LAM * dt, (N, DAYS))
        jsum = rng.normal(MJ * k, SJ * np.sqrt(np.maximum(k, 1e-12)) * (k > 0))
        lr = lr + jsum - LAM * dt * (math.exp(MJ + 0.5 * SJ ** 2) - 1)
    S = S0 * np.exp(np.concatenate([np.zeros((N, 1)), np.cumsum(lr, axis=1)], axis=1))
    realised = lr.std(axis=1, ddof=1) / math.sqrt(dt)
    hedge_days = set(np.linspace(0, DAYS, hedges, endpoint=False).round().astype(int))
    pnl = np.zeros(N); pos = np.zeros(N); cost = np.zeros(N)
    for t in range(DAYS):
        if t in hedge_days:
            new = iv.bs_delta(S[:, t], K0, T0 - t * dt, SI)
            cost += np.abs(new - pos) * S[:, t] * stock_cost_bp * 1e-4
            pos = new
        pnl -= pos * (S[:, t + 1] - S[:, t])
    cost += np.abs(pos) * S[:, -1] * stock_cost_bp * 1e-4          # unwind the hedge at expiry
    entry = float(iv.bs_call(S0, K0, T0, SI + opt_halfspread_pts / 100)) - PREMIUM   # buy at the ask: pay half the spread
    pnl += np.maximum(S[:, -1] - K0, 0.0) - PREMIUM - entry - cost
    gap = (realised - SI) * 100
    return dict(mean=float(pnl.mean()), sd=float(pnl.std()), p5=float(np.percentile(pnl, 5)),
                r2=float(np.corrcoef(gap, pnl)[0, 1] ** 2), total_cost=float(cost.mean() + entry))

SCENARIOS = [
    ("Base:\ndaily hedge", dict()),
    ("Hedge 5\ntimes", dict(hedges=5)),
    ("Add\njumps", dict(jumps=True)),
    ("Add\ncosts", dict(stock_cost_bp=1.0, opt_halfspread_pts=0.5)),
    ("Jumps, costs,\n5 hedges", dict(hedges=5, jumps=True, stock_cost_bp=1.0, opt_halfspread_pts=0.5)),
]

def main():
    print(f"Premium {PREMIUM:.3f}, vega per volatility point {VEGA_PT:.4f}")
    print(f"{'scenario':<28}{'mean P&L':>9}{'sd':>7}{'5th pct':>9}{'R2':>6}{'cost':>7}{'breakeven (vol pts)':>21}")
    res = []
    for lab, kw in SCENARIOS:
        r = run(**kw); res.append(r)
        print(f"{lab.replace(chr(10), ' '):<28}{r['mean']:>9.3f}{r['sd']:>7.3f}{r['p5']:>9.3f}{r['r2']:>6.2f}"
              f"{r['total_cost']:>7.3f}{r['total_cost'] / VEGA_PT:>21.2f}")
    print(f"\nTotal cost as a share of the premium in the 'costs' scenario: {res[3]['total_cost'] / PREMIUM:.1%}")

    bps, spreads = [0.5, 1.0, 2.0], [0.25, 0.5, 1.0]
    grid = np.array([[run(stock_cost_bp=b, opt_halfspread_pts=s)["total_cost"] / VEGA_PT for s in spreads] for b in bps])
    print("\nBreakeven edge (volatility points that realised must beat implied by, on average), daily hedging")
    print("                     option half-spread (vol points)")
    print("  stock cost (bp)   " + "".join(f"{s:>8.2f}" for s in spreads))
    for b, row in zip(bps, grid):
        print(f"  {b:>10.1f}        " + "".join(f"{v:>8.2f}" for v in row))
    plot(res, grid, bps, spreads)

def plot(res, grid, bps, spreads):
    BG, INK, MUTED = "#0B1220", "#F4F6FB", "#A9B6CF"
    BLUE, ORANGE, GREEN = "#3987e5", "#d95926", "#199e70"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    fig.suptitle("Frictions: what the hedged-option edge has to overcome (simulated, synthetic data)",
                 fontsize=15, fontweight="bold", y=1.0)
    labs = [s[0] for s in SCENARIOS]; x = np.arange(len(labs))

    b = ax[0].bar(x, [r["r2"] for r in res], color=BLUE, width=.62)
    for r_, v in zip(b, [r["r2"] for r in res]):
        ax[0].text(r_.get_x() + r_.get_width() / 2, v + .015, f"{v:.2f}", ha="center", color=INK)
    ax[0].set_xticks(x); ax[0].set_xticklabels(labs, fontsize=9); ax[0].set_ylim(0, 1.0)
    ax[0].set_ylabel("R² of P&L on (realised - implied) volatility")
    ax[0].set_title("The link gets noisier", color=INK, loc="left")

    vals = [r["mean"] for r in res]
    b = ax[1].bar(x, vals, color=ORANGE, width=.62)
    for r_, v in zip(b, vals):
        ax[1].text(r_.get_x() + r_.get_width() / 2, v - .008, f"{v:.3f}", ha="center", va="top", color=INK)
    ax[1].axhline(0, color=MUTED, lw=1)
    ax[1].set_xticks(x); ax[1].set_xticklabels(labs, fontsize=9); ax[1].set_ylim(min(vals) * 1.35, 0.02)
    ax[1].set_ylabel("Average hedged P&L per option")
    ax[1].set_title("Costs push the average below zero", color=INK, loc="left")

    im = ax[2].imshow(grid, cmap="Oranges", aspect="auto", vmin=0, vmax=grid.max() * 1.25)
    for i in range(len(bps)):
        for j in range(len(spreads)):
            ax[2].text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color=INK if grid[i, j] > 1.3 else "#0B1220", fontsize=12, fontweight="bold")
    ax[2].set_xticks(range(len(spreads))); ax[2].set_xticklabels([f"{s:.2f}" for s in spreads])
    ax[2].set_yticks(range(len(bps))); ax[2].set_yticklabels([f"{b_:.1f}" for b_ in bps])
    ax[2].set_xlabel("Option half-spread (volatility points)"); ax[2].set_ylabel("Stock trading cost (bp per share traded)")
    ax[2].set_title("Edge needed just to break even (vol points)", color=INK, loc="left", fontsize=12)

    for a in ax[:2]:
        for s in ("top", "right"): a.spines[s].set_visible(False)
        a.grid(color=MUTED, alpha=.15, axis="y")
    ax[2].spines[:].set_visible(False)
    fig.text(0.01, -0.02, f"One-month at-the-money call bought at 20% implied volatility, {N:,} simulated months, seed 42. Cost levels are assumptions. "
             "This measures the hurdle, not whether any forecast clears it. Education only.", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig("frictions.png", dpi=160, bbox_inches="tight", facecolor=BG)

if __name__ == "__main__":
    main()
