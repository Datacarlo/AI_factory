# Analytical pricing

A closed-form engine evaluates a formula for each row. The catalogue recipe specifies where a formula applies. Model parameters, product terms and the pricing measure determine the formula.

## European equity options

For spot S, strike K, constant rate r, dividend yield q, volatility σ and maturity T, let d₁ = [log(S/K) + (r − q + σ²/2)T]/(σ√T) and d₂ = d₁ − σ√T. Write Φ for the standard normal distribution function.

- Call = S exp(−qT) Φ(d₁) − K exp(−rT) Φ(d₂).
- Put = K exp(−rT) Φ(−d₂) − S exp(−qT) Φ(−d₁).

## Other Black–Scholes payoffs

With D = exp(−rT) and Q = exp(−qT), a digital call paying one is D Φ(d₂). An asset-or-nothing call is S Q Φ(d₁). The corresponding puts use Φ(−d₂) and Φ(−d₁). A straddle is the sum of a vanilla call and put.

For a gap call, compute d₁ and d₂ at the **trigger** strike. Its price is S Q Φ(d₁) − K D Φ(d₂), where K is the **payoff** strike. A gap put uses K D Φ(−d₂) − S Q Φ(−d₁).

For a geometric Asian on n fixing dates tᵢ, log average spot is normal. Its mean is log(S) + (r − q − σ²/2) Σ tᵢ/n. Its variance is σ² Σᵢⱼ min(tᵢ,tⱼ)/n². Apply a discounted lognormal call or put to that distribution. The arithmetic Asian uses simulated averages.

For a forward-start call with reset at u and strike multiplier k, use S exp(−q u) times the price of a unit-spot call with strike k and maturity T − u. The same identity holds for puts.

For a range accrual, compute the lognormal probability of lying inside the performance corridor at each fixing. Sum the probabilities times the per-fixing coupon, add principal and discount to maturity.

See [lognormal option values](lognormal_option.cuh), [Black–Scholes](../model/equity/markovian/black_scholes/README.md) and the [interest rate formulas](../fixed_income/README.md).

## In this folder

- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [lognormal_option.cuh](lognormal_option.cuh) — Discounted lognormal option primitives shared across asset classes.
- [closed_form_kernels.cuh](closed_form_kernels.cuh) — Generic grid-stride CUDA execution for independent closed-form prices.
- [closed_form_price_delta_kernels.cuh](closed_form_price_delta_kernels.cuh) — Grid-stride price/spot-delta execution using an existing closed-form evaluator.
- [concepts.cuh](concepts.cuh) — Interfaces required by the numerical policies in this directory.
- [cooperative_closed_form_kernels.cuh](cooperative_closed_form_kernels.cuh) — Generic one-block-per-price CUDA execution for cooperative closed forms.
