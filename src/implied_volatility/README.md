# European implied volatility

For a European equity call or put, implied volatility is the annualized volatility σ that solves **Black–Scholes(S₀, K, T, r, q, σ) = reported price**. K is the absolute strike, T is in years, r is the risk-free rate and q is the dividend yield.

The catalogue includes this field for non-Black–Scholes European calls and puts. At expiry or at or below discounted intrinsic value, it reports zero. At or above the theoretical upper bound, the calculation uses the largest single-precision price below that bound. These conventions preserve the central price in the dataset.

## In this folder

- [european.hpp](european.hpp) defines the inputs for one quote and the function for inverting a batch of calls or puts.
- [european_kernel.cu](european_kernel.cu) solves one quote per GPU thread. It uses a Newton step when the proposal stays inside the search interval and bisects otherwise.
