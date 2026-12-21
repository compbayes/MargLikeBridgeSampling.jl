```@meta
CurrentModule = MargLikeBridgeSampling
```

# MargLikeBridgeSampling.jl

## Description

Estimation of the log marginal likelihood `log p(y)` from posterior draws by iterative bridge
sampling (Meng and Wong, 1996; Gronau et al., 2017). The draws can come from any MCMC sampler.
A proposal distribution is fitted to the draws, and the marginal likelihood is estimated from
the log posterior evaluated at the posterior draws and at draws from the proposal. The
numerical standard error accounts for the autocorrelation of the MCMC draws.

The package is under development and the interface may change.

## Example

A normal model with known variance, ``y_i \sim N(\mu, 1)`` and ``\mu \sim N(0, 1)``, where the
posterior and the marginal likelihood are known. The draws can come from any sampler; here they
are exact posterior draws.

```jldoctest index
julia> using MargLikeBridgeSampling, Distributions, LinearAlgebra, Random

julia> y = [0.3, -1.2, 0.8, 2.0];

julia> logposterior(θ) = sum(logpdf.(Normal(θ[1], 1), y)) + logpdf(Normal(0, 1), θ[1]);

julia> rng = Xoshiro(1);

julia> draws = rand(rng, Normal(sum(y) / 5, sqrt(1 / 5)), 10_000, 1);  # one draw per row

julia> bridgesampling(rng, draws, logposterior)
BridgeEstimate(log marginal likelihood = -7.205, NSE = 0.00016)

julia> round(logpdf(MvNormal(zeros(4), I + ones(4, 4)), y); digits = 4)  # exact
-7.2045
```

The draws must be on the unconstrained scale, and the log posterior must include all
normalizing constants and the log Jacobian of any transformation. The [Method](method.md) page
describes the estimator and its numerical standard error. The examples estimate the marginal
likelihood of a [linear regression with a Gibbs sampler](examples/nig_regression.md) and of a
[logistic regression with HMC](examples/logistic_regression.md), checked against the exact or
numerically integrated value.

## Installation

The package is in the [CompBayesRegistry](https://github.com/compbayes/CompBayesRegistry),
which must first be added to your Julia. Type `]` in the Julia REPL, followed by
```
registry add https://github.com/compbayes/CompBayesRegistry.git
add MargLikeBridgeSampling
```

## Authors and contributors

- Mattias Villani (author)
- Claude (Anthropic), contributor: wrote the code from scratch, following the design in
  `PLAN.md`

The package is developed in milestones, each a pull request that Mattias Villani reviews and
merges.
