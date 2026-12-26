# Implied volatility: the market's price of future movement

Three **simulated teaching cases** for curious traders. All data is synthetic, with zero interest rates and no dividends.

![Price and volatility, solver behaviour and hedged P&L against the volatility gap](implied_volatility.png)

## The formulas
Black-Scholes price of a call (S spot, K strike, T years, σ volatility):

C = S·N(d₁) − K·N(d₂), where d₁ = [ln(S/K) + ½σ²T] / (σ√T) and d₂ = d₁ − σ√T

*Read aloud:* "The call price is spot times the normal probability of d one, minus strike times the normal probability of d two. D one is the log of spot over strike, plus half the variance times time, all divided by volatility times the square root of time. D two is d one minus volatility times the square root of time."

Vega (price change for a 1.00 change in volatility): ν = S·φ(d₁)·√T

*Read aloud:* "Vega is spot times the normal density at d one, times the square root of time."

Newton's method for implied volatility: σ_new = σ − (C(σ) − price) / ν(σ)

*Read aloud:* "The new volatility guess is the old guess, minus the price error divided by vega."

Delta-hedged P&L: roughly the sum over time of ½·Γ·S²·(σ_realised² − σ_implied²)·Δt

*Read aloud:* "A delta-hedged option earns about half gamma times spot squared times the gap between realised variance and implied variance, summed over each time step."

**Implied volatility** is the σ that makes the formula match the market price.

## Case 1: a price and a volatility are the same information
Spot 100, strike 100, one month (21 trading days), zero rates.

| Volatility | 10% | 15% | 20% | 30% | 40% |
|---|---|---|---|---|---|
| Call price | 1.152 | 1.727 | 2.303 | 3.454 | 4.604 |

One volatility point is worth about 0.115, which is 5.0% of the 2.30 premium. Inverting the price 2.3030 returns 20.0000%.

## Case 2: solving for it
Newton from a 50% start needs 3 steps at the money. Bisection needs 32 steps.

56 strikes from 80 to 135 (option prices above 1e-7), true volatility 20%:

| Newton's starting guess | Strikes solved |
|---|---|
| 5% | 8 of 56 |
| 10% | 20 of 56 |
| 30% | 56 of 56 |
| 50% | 56 of 56 |
| 100% | 56 of 56 |
| 200% | 56 of 56 |

Bisection solves all 56 from any start, with a median of 25 steps. A hybrid (Newton steps kept inside a bracket, bisection when Newton leaves it) solves all 56, with a median of 7 and a maximum of 11 steps. Far out of the money, the price barely reacts to volatility (tiny vega), so a bad starting guess sends Newton off the map.

## Case 3: what implied volatility means in profit and loss
Buy the one-month at-the-money call at 20% implied volatility and hedge delta every day. 5,000 simulated months, seed 42. Realised volatility differs by path (average 19.7%, median 18.7%). By construction, realised variance matches implied on average, so the average result is about zero.

| | Result |
|---|---|
| Mean hedged P&L | −0.002 per option (−0.1% of premium) |
| P&L per volatility point of (realised − implied) | 0.119 (vega per point is 0.115) |
| R² of P&L on the volatility gap | 0.82 |

| Realised minus implied | Share of paths | Mean P&L | Paths that make money |
|---|---|---|---|
| Below −3 points | 39.4% | −0.709 | 1% |
| −3 to +3 points | 33.8% | −0.003 | 51% |
| Above +3 points | 26.8% | +1.037 | 99% |

You pay implied volatility when you buy the option and earn the realised volatility by hedging. The gap is what you win or lose.

## Run it
```bash
pip install -r requirements.txt
python implied_vol_sim.py      # the three cases above
python frictions_sim.py        # follow-up: frictions and the edge needed (see below)
```

## Limits
- Black-Scholes with constant volatility, zero rates and dividends, and no transaction costs.
- Daily hedging leaves discretisation noise, which is why R² is 0.82 and not 1.
- Realised volatility is constant inside each path, which real markets are not.
- Realised variance averages the implied variance by construction. This is not a claim about real markets, where the gap between implied and realised volatility varies and has no guaranteed sign.
- Real implied volatility changes with strike and expiry (the smile, Day 12).

## Possible extensions
Use stochastic volatility or a skewed smile, compare strikes, use real option quotes, test a volatility forecast against the implied one (see the follow-up for what it would have to beat).

*For learning purposes, not financial advice.*

## Follow-up: do frictions erase the relationship? (`frictions_sim.py`)
A reader asked whether a volatility forecast (for example GARCH) would still show an edge after realistic costs. **This project does not test any forecast.** It measures the hurdle that any forecast would have to clear. Same setup as Case 3: buy the one-month at-the-money call at 20% implied volatility and delta-hedge it, now adding fewer hedges, price jumps and costs. 5,000 simulated months, seed 42.

| Scenario | Average P&L per option | Spread of P&L (sd) | 5th percentile | R² of P&L on the volatility gap |
|---|---|---|---|---|
| Base: daily hedging, no jumps, no costs | −0.002 | 0.90 | −1.20 | 0.82 |
| Hedge only 5 times in the month | −0.002 | 1.17 | −1.52 | 0.44 |
| Add price jumps (same total variance) | −0.020 | 1.00 | −1.29 | 0.81 |
| Add costs: 1 bp per share traded, 0.5 vol-point half-spread | −0.084 | 0.90 | −1.27 | 0.82 |
| Jumps, costs and 5 hedges together | −0.093 | 1.21 | −1.67 | 0.51 |

The total cost in the costs scenario is 0.082 per option, which is 3.5% of the premium.

**Edge needed just to break even:** realised volatility has to beat implied volatility, on average, by at least

edge_breakeven = total cost ÷ vega per volatility point

*Read aloud:* "The break-even edge, in volatility points, is the total cost per option divided by the option's price change per volatility point."

With a vega of 0.115 per point, 0.082 ÷ 0.115 ≈ 0.71 points. It moves with the cost assumptions (daily hedging):

| Stock cost (bp per share) | Half-spread 0.25 pts | 0.50 pts | 1.00 pts |
|---|---|---|---|
| 0.5 | 0.35 | 0.60 | 1.10 |
| 1.0 | 0.46 | 0.71 | 1.21 |
| 2.0 | 0.67 | 0.92 | 1.42 |

![Frictions](frictions.png)

Reading:
- Hedging less often is the biggest source of noise here: R² halves with only 5 hedges.
- My variance-matched jumps barely changed the relationship, so they are a mild test. A skewed smile and stochastic volatility are not tested.
- Costs lower the average and set a hurdle. A forecast has to beat the market's own forecast (the implied volatility) by more than this hurdle, out of sample.
- Cost levels are my assumptions, not market quotes. Real costs depend on the market, the size and the time.

Not tested: any GARCH or other forecast, skew, stochastic volatility, real option quotes.
