# MargLikeBridgeSampling.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://compbayes.github.io/MargLikeBridgeSampling.jl/dev)
[![Build Status](https://github.com/compbayes/MargLikeBridgeSampling.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/compbayes/MargLikeBridgeSampling.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/compbayes/MargLikeBridgeSampling.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/compbayes/MargLikeBridgeSampling.jl)

## Description

Julia implementation of iterative bridge sampling (Meng and Wong, 1996) for estimating the log
marginal likelihood from posterior draws, as in

> Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U., Marsman, M., Leslie, D. S.,
> Forster, J. J., Wagenmakers, E.-J. and Steingroever, H. (2017). A tutorial on bridge sampling.
> *Journal of Mathematical Psychology*, 81, 80–97.

The draws can come from any MCMC sampler, for example Turing, and the package has no dependency
on a probabilistic programming language. You supply a matrix of posterior draws on the
unconstrained scale and the log posterior on the same scale, and get the estimated log marginal
likelihood with its numerical standard error. The package was written for
[PartialMarginalLikelihood.jl](https://github.com/compbayes/PartialMarginalLikelihood.jl),
and is a companion to
[MargLikeGibbsOutput.jl](https://github.com/compbayes/MargLikeGibbsOutput.jl).

The package is written from the papers and is not a port of the R package
[bridgesampling](https://CRAN.R-project.org/package=bridgesampling) (Gronau, Singmann and
Wagenmakers, 2020). It follows some of that package's defaults, and its results were checked
against it.

The package is under development and the interface may change.

## Example

A normal model with known variance, `yᵢ ~ N(μ, 1)` and `μ ~ N(0, 1)`, where the posterior
and the marginal likelihood are known. The draws can come from any sampler; here they are
exact posterior draws.

```julia
using MargLikeBridgeSampling, Distributions, Random

y = [0.3, -1.2, 0.8, 2.0]
logposterior(θ) = sum(logpdf.(Normal(θ[1], 1), y)) + logpdf(Normal(0, 1), θ[1])

rng = Xoshiro(1)
draws = rand(rng, Normal(sum(y) / 5, sqrt(1 / 5)), 10_000, 1)  # one draw per row
bridgesampling(rng, draws, logposterior)
# BridgeEstimate(log marginal likelihood = -7.205, NSE = 0.00016)
```

The exact value is `log p(y) = −7.2045`. The documentation has a page on the method and two
worked examples: a linear regression with a Gibbs sampler and a logistic regression with HMC
draws from AdvancedHMC, both checked against the exact or numerically integrated marginal
likelihood.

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
  [PLAN.md](PLAN.md)

The package is developed in milestones, each a pull request that Mattias Villani reviews and
merges.
