# Method

This page describes what [`bridgesampling`](@ref) computes. The method is iterative optimal
bridge sampling (Meng and Wong, 1996), as described by Gronau et al. (2017) and implemented in
the R package bridgesampling (Gronau, Singmann and Wagenmakers, 2020).

## Bridge sampling

Let ``q(\theta) = p(y \mid \theta)\, p(\theta)`` be the unnormalized posterior, so that the
marginal likelihood is its normalizing constant, ``p(y) = \int q(\theta)\, d\theta``, and
``p(\theta \mid y) = q(\theta)/p(y)``. Let ``g(\theta)`` be a normalized proposal density
that resembles the posterior. For any bridge function ``h(\theta)``,

```math
p(y) = \frac{E_g\big[q(\theta)\, h(\theta)\big]}{E_{p(\theta \mid y)}\big[g(\theta)\, h(\theta)\big]},
```

since both expectations equal ``\int q(\theta) g(\theta) h(\theta)\, d\theta`` up to the
factor ``p(y)``. The numerator is estimated from ``N_2`` draws ``\hat\theta_j`` from the
proposal and the denominator from ``N_1`` posterior draws ``\tilde\theta_i``.

## The iterative scheme

The bridge function that minimizes the relative mean squared error for independent draws
(Meng and Wong, 1996) is

```math
h(\theta) \propto \frac{1}{s_1 q(\theta) + s_2\, p(y)\, g(\theta)}, \qquad
s_1 = \frac{N_1}{N_1 + N_2}, \quad s_2 = 1 - s_1.
```

It depends on the unknown ``p(y)``, so the estimate is iterated. With the log density
ratios

```math
l_{1i} = \log q(\tilde\theta_i) - \log g(\tilde\theta_i), \qquad
l_{2j} = \log q(\hat\theta_j) - \log g(\hat\theta_j),
```

the estimate ``r \approx p(y)`` is updated by (Gronau et al., 2017, eq. 7)

```math
r^{(t+1)} =
\frac{\dfrac{1}{N_2} \sum_{j=1}^{N_2} \dfrac{e^{l_{2j}}}{s_1 e^{l_{2j}} + s_2 r^{(t)}}}
     {\dfrac{1}{N_1} \sum_{i=1}^{N_1} \dfrac{1}{s_1 e^{l_{1i}} + s_2 r^{(t)}}}.
```

The log density ratios can be large, so everything is computed on the log scale, relative to
``l^* = \operatorname{median}(l_1)`` as in the R package, with log-sum-exp for the sums. The
iteration stops when the relative change in ``r`` is below `tol` (by default ``10^{-10}``), or
after `maxiter` iterations with a warning. It usually converges in a handful of iterations.

## Split chain

The proposal is fitted to the draws, and fitting and evaluating it on the same draws biases
the estimate. By default (`split = true`), the proposal is fitted to the first half of the
draws, and the bridge is evaluated at the second half, as in the R package. The draws should
be in sampling order, after burn-in. With `split = false`, all draws are used for both, which
is only useful for comparison.

## Weights for autocorrelated draws

The optimal bridge function above assumes independent draws. MCMC draws are autocorrelated,
and carry less information than their number suggests. By default (`ess = true`), ``N_1`` in
the weights ``s_1, s_2`` is replaced by the effective sample size of the bridge draws, as the R
package does by default. The effective sample size is the median over the parameters of
``n \operatorname{Var}(\theta_k) / 2\pi S_{\theta_k}(0)``, with the spectral density at
frequency zero ``S`` estimated as described below, which is the same as `effectiveSize` in the
R package coda.

The weights give more weight to the independent proposal draws. In the comparison with the
reference implementations (see below), they reduce the standard deviation of
``\log \hat p(y)`` by a factor of up to about three for slowly mixing random walk Metropolis
chains, and make no difference for independent draws. With `ess = false`, the weights use the
number of draws.

## Proposal

The proposal is a [`Proposal`](@ref) type, fitted to the draws with [`fitproposal`](@ref).
[`NormalProposal`](@ref) is a multivariate normal with the mean and covariance of the draws.
A normal proposal works well when the posterior is close to normal on the unconstrained scale,
which is why the draws must be on that scale: positive parameters on the log scale,
probabilities on the logit scale, and so on, with the log Jacobian of the transformation in
the log posterior. The number of proposal draws ``N_2`` is by default the number of bridge
draws.

The [diagnostic plots](examples/nig_regression.md#Diagnostics) in the examples compare the
distributions of ``l_1`` and ``l_2``. They are nearly constant at ``\log p(y)`` when the proposal
matches the posterior, and the estimate becomes unreliable when the two distributions barely
overlap.

## Numerical standard error

The NSE is the square root of the relative mean squared error of ``\hat p(y)``
(Frühwirth-Schnatter, 2004; Gronau et al., 2017), which by the delta method approximates the
standard error of ``\log \hat p(y)``:

```math
\mathrm{RE}^2 = \frac{1}{N_2} \frac{\operatorname{Var}_g(f_1)}{E_g(f_1)^2}
  + \frac{\rho_{f_2}(0)}{N_1} \frac{\operatorname{Var}_{p(\theta \mid y)}(f_2)}{E_{p(\theta \mid y)}(f_2)^2},
```

with

```math
f_1(\theta) = \frac{\hat p(\theta \mid y)}{s_1 \hat p(\theta \mid y) + s_2 g(\theta)}
  \text{ at the proposal draws}, \qquad
f_2(\theta) = \frac{g(\theta)}{s_1 \hat p(\theta \mid y) + s_2 g(\theta)}
  \text{ at the posterior draws},
```

``\hat p(\theta \mid y) = q(\theta)/\hat p(y)``, and the same weights ``s_1, s_2`` as in the
iteration. The proposal draws are independent. The posterior draws are not, and
``\rho_{f_2}(0)`` is the normalized spectral density of ``f_2`` at frequency zero (the
integrated autocorrelation time, one for independent draws), so that
``\rho_{f_2}(0) \operatorname{Var}(f_2) = 2\pi S_{f_2}(0)``.

By default, ``2\pi S_{f_2}(0)`` is estimated from an autoregression fitted by Yule–Walker, with
the order chosen by AIC up to ``\lfloor 10 \log_{10} n \rfloor``. This is the estimator of
`spectrum0.ar` in coda and agrees with it to 12 digits. An integer `lags` gives a Newey–West
estimate with that many lags instead. It understates the NSE for autocorrelated draws unless
`lags` is large. With 10 lags and random walk Metropolis draws, the mean reported NSE was
0.35–0.77 of the actual standard deviation, against 0.83–1.02 for the autoregressive estimate
(see the comparison below).

### Estimates from common random numbers

The relative mean squared error comes from the delta method. The estimate of ``p(y)`` is a
ratio of a mean of ``f_1`` over the proposal draws and a mean of ``f_2`` over the posterior
draws, so to first order

```math
\log \hat p(y) - \log p(y) \approx \frac{1}{N_2} \sum_j \frac{f_1(\tilde\theta_j)}{E_g(f_1)}
  - \frac{1}{N_1} \sum_i \frac{f_2(\theta_i)}{E_{p(\theta \mid y)}(f_2)},
```

one term per proposal draw ``\tilde\theta_j`` and one per posterior draw ``\theta_i``. The two
means are independent, and their variances are the two terms of ``\mathrm{RE}^2``.

A difference of log marginal likelihoods for heavily overlapping data, such as
``\log \hat p(y) - \log \hat p(y_{1:t})``, is much more accurate if both runs start from the
same random number state. Their errors are then positively correlated and largely cancel, but
their standard errors no longer add in quadrature. [`pairednse`](@ref) gives the numerical
standard error of any linear combination ``\sum_k c_k \log \hat p_k`` of such estimates. Draw
``i`` of each run used the same random numbers, so the draws come in pairs, as in a paired
comparison of two means: the combination is formed draw by draw, separately for the proposal
and the posterior draws, and its standard error comes from the two series as above.

This needs the runs to stay in step. A rejection sampler can take more random numbers in one
run than in another, after which the draws of the two runs no longer line up. Such a run has a
larger error, but also a larger paired NSE: with exact draws from a normal–inverse-gamma
posterior, whose gamma sampler has a rejection step, the errors divided by their paired NSEs
had a root mean square of about one over 300 runs.

## Comparison with other implementations

The package was compared with the R package bridgesampling (1.2.1) and with
[sqwayer/BridgeSampling.jl](https://github.com/sqwayer/BridgeSampling.jl) (0.2.1), on five
conjugate models with iid and random walk Metropolis draws and 200 replications each. The
script and the full results are in
[`notes/m3-compare-references`](https://github.com/compbayes/MargLikeBridgeSampling.jl/tree/main/notes/m3-compare-references).

- From the same log density ratios, the three implementations give the same estimate to
  about ``10^{-11}``.
- The reported NSE was 0.83–1.02 of the actual standard deviation in all 15 settings. It equals
  `mcse_logml` in the R package.
- The R package's `error_measures()`, which `summary()` prints as the percentage error,
  understates the error (0.46–0.74 of the actual standard deviation), since it multiplies the
  spectral density by ``\operatorname{Var}(f_2)`` once more. See
  [`notes/r-bridgesampling-error-measures`](https://github.com/compbayes/MargLikeBridgeSampling.jl/tree/main/notes/r-bridgesampling-error-measures).
- BridgeSampling.jl fits the proposal to the even draws and evaluates the bridge at the odd
  draws. For autocorrelated draws these are far from independent, and the estimate is biased
  (up to 2.4 standard deviations for slowly mixing chains). Its error estimate is inflated for
  autocorrelated draws.

## References

- Frühwirth-Schnatter, S. (2004). Estimating marginal likelihoods for mixture and Markov
  switching models using bridge sampling techniques. *The Econometrics Journal* 7, 143–167.
- Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U., Marsman, M., Leslie, D. S.,
  Forster, J. J., Wagenmakers, E.-J. and Steingroever, H. (2017). A tutorial on bridge
  sampling. *Journal of Mathematical Psychology* 81, 80–97.
- Gronau, Q. F., Singmann, H. and Wagenmakers, E.-J. (2020). bridgesampling: An R package for
  estimating normalizing constants. *Journal of Statistical Software* 92(10).
- Meng, X.-L. and Wong, W. H. (1996). Simulating ratios of normalizing constants via a simple
  identity: a theoretical exploration. *Statistica Sinica* 6, 831–860.
