"""
    BridgeEstimate

The log marginal likelihood estimate returned by [`bridgesampling`](@ref).

# Fields
- `logmarglik`: the estimated log marginal likelihood `log p(y)`.
- `nse`: its numerical standard error, the square root of the relative mean squared error of
  `p̂(y)` (Frühwirth-Schnatter, 2004).
- `iterations`: the number of iterations of the iterative scheme.
- `converged`: whether the iterative scheme converged within `maxiter` iterations.
- `proposal`: the fitted proposal distribution.
- `l₁`, `l₂`: the log density ratios `log q(θ) − log g(θ)` at the posterior draws and at the
  proposal draws, where `q` is the unnormalized posterior and `g` the proposal density.
- `s₁`: the weight of the posterior draws in the bridge function.
- `lags`: the spectral density estimate in the NSE, `nothing` for the autoregression.

`l₁`, `l₂` and `s₁` determine the terms whose means carry the error of `logmarglik`, which
[`pairednse`](@ref) uses to combine estimates from runs with common random numbers.
"""
struct BridgeEstimate{P}
    logmarglik::Float64
    nse::Float64
    iterations::Int
    converged::Bool
    proposal::P
    l₁::Vector{Float64}
    l₂::Vector{Float64}
    s₁::Float64
    lags::Union{Nothing,Int}
end

"""
    bridgesampling([rng], draws, logposterior; proposal = NormalProposal(), split = true,
                   nproposal = nothing, ess = true, tol = 1e-10, maxiter = 1_000,
                   lags = nothing) -> BridgeEstimate

The log marginal likelihood `log p(y)` by iterative optimal bridge sampling (Meng and Wong,
1996; Gronau et al., 2017).

# Arguments
- `draws`: an `ndraws × d` matrix of posterior draws, one draw per row, on the unconstrained
  scale. They can come from any sampler.
- `logposterior(θ)`: the unnormalized log posterior `log p(y | θ) + log p(θ)`, with all
  normalizing constants, for a vector `θ` on the same scale as the draws. It includes the log
  Jacobian of any transformation to the unconstrained scale.
- `proposal`: a [`Proposal`](@ref), fitted to the draws with [`fitproposal`](@ref).
- `split`: fit the proposal to the first half of the draws and evaluate the bridge at the second
  half, as in the R package `bridgesampling`. With `split = false` all draws are used for both,
  which biases the estimate downwards.
- `nproposal`: the number of draws from the proposal, by default the number of posterior draws
  that the bridge is evaluated at.
- `ess`: weight the posterior draws in the bridge function by their effective sample size,
  as the R package `bridgesampling` does by default. For autocorrelated MCMC draws this gives
  more weight to the independent proposal draws, which reduces the variance of the estimate.
  With `ess = false` the weights are the numbers of draws.
- `tol`, `maxiter`: the iteration stops when the relative change in the estimate of `p(y)` is
  below `tol`, or after `maxiter` iterations with a warning.
- `lags`: the estimate of the spectral density at frequency zero, for the NSE. By default
  (`nothing`) it comes from an autoregression with the order chosen by AIC, as
  `spectrum0.ar` in the R package coda. An integer gives a Newey–West estimate with that many
  lags instead, which understates the NSE for slowly mixing chains unless `lags` is large.

The iterative scheme updates the estimate `r` of `p(y)` by

    r ← [(1/N₂) ∑ⱼ exp(l₂ⱼ)/(s₁ exp(l₂ⱼ) + s₂ r)] / [(1/N₁) ∑ᵢ 1/(s₁ exp(l₁ᵢ) + s₂ r)],

where `l₁ᵢ` and `l₂ⱼ` are the log density ratios `log q(θ) − log g(θ)` of the unnormalized
posterior `q` and the proposal density `g` at the `N₁` posterior draws and the `N₂` proposal
draws, and `s₁ = 1 − s₂ = N₁/(N₁ + N₂)`, with `N₁` replaced by the effective sample size of
the posterior draws (the median over the parameters) if `ess = true`. It is computed on the
log scale, relative to the median of `l₁`, as in the R package `bridgesampling`.

The NSE is the square root of the relative mean squared error of `p̂(y)` (Frühwirth-Schnatter,
2004; Gronau et al., 2017, eq. 17), which by the delta method approximates the standard error of
`log p̂(y)`. It accounts for the autocorrelation of MCMC draws through the spectral density at
frequency zero. The draws must be in sampling order for this, and the second half must be long
enough to estimate the autocorrelation.

# Examples
A normal model with known variance, where the posterior and the marginal likelihood are known:
```jldoctest
julia> using Distributions, Random

julia> y = [0.3, -1.2, 0.8, 2.0];  # yᵢ ~ N(μ, 1), μ ~ N(0, 1)

julia> logposterior(θ) = sum(logpdf.(Normal(θ[1], 1), y)) + logpdf(Normal(0, 1), θ[1]);

julia> rng = Xoshiro(1);

julia> draws = rand(rng, Normal(sum(y) / 5, sqrt(1 / 5)), 10_000, 1);

julia> estimate = bridgesampling(rng, draws, logposterior)
BridgeEstimate(log marginal likelihood = -7.205, NSE = 0.00016)

julia> exact = logpdf(MvNormal(zeros(4), [i == j ? 2.0 : 1.0 for i in 1:4, j in 1:4]), y);

julia> abs(estimate.logmarglik - exact) < 0.001
true
```
"""
function bridgesampling(rng::AbstractRNG, draws::AbstractMatrix, logposterior;
        proposal::Proposal = NormalProposal(), split::Bool = true, nproposal = nothing,
        ess::Bool = true, tol = 1e-10, maxiter::Integer = 1_000,
        lags::Union{Nothing,Integer} = nothing)
    fitdraws, bridgedraws = splitdraws(draws, split)
    nproposal = something(nproposal, size(bridgedraws, 1))
    nproposal ≥ 2 || throw(ArgumentError("nproposal must be at least 2"))
    g = fitproposal(proposal, fitdraws)
    proposaldraws = rand(rng, g, nproposal)
    l₁ = [logposterior(θ) - logpdf(g, θ) for θ in eachrow(bridgedraws)]
    l₂ = [logposterior(θ) - logpdf(g, θ) for θ in eachcol(proposaldraws)]
    all(isfinite, l₁) ||
        throw(DomainError(l₁, "the log posterior must be finite at all posterior draws"))
    all(l -> !isnan(l) && l < Inf, l₂) ||
        throw(DomainError(l₂, "the log posterior is NaN or Inf at a proposal draw"))
    neff = ess ? effectivesize(bridgedraws) : size(bridgedraws, 1)
    s₁ = neff / (neff + nproposal)
    logml, iterations, converged = iterativescheme(l₁, l₂, s₁; tol, maxiter)
    converged || @warn "Bridge sampling did not converge in $maxiter iterations."
    nse = termsnse(errorterms(l₁, l₂, logml, s₁), lags)
    return BridgeEstimate(logml, nse, iterations, converged, g, l₁, l₂, s₁, lags)
end

# The draws the proposal is fitted to, and the draws the bridge is evaluated at.
function splitdraws(draws, split)
    ndraws = size(draws, 1)
    ndraws ≥ (split ? 4 : 2) ||
        throw(ArgumentError("at least $(split ? 4 : 2) posterior draws are needed"))
    split || return draws, draws
    half = ndraws ÷ 2
    return view(draws, 1:half, :), view(draws, half+1:ndraws, :)
end

bridgesampling(draws::AbstractMatrix, logposterior; kwargs...) =
    bridgesampling(default_rng(), draws, logposterior; kwargs...)

# The iterative scheme of Meng and Wong (1996, eq. 4.1) on the log scale, with the weight s₁ of
# the posterior draws in the bridge function and the log density ratios shifted by
# l* = median(l₁). Returns log p̂(y), the number of iterations and whether it converged.
function iterativescheme(l₁, l₂, s₁; tol, maxiter)
    N₁, N₂ = length(l₁), length(l₂)
    logs₁, logs₂ = log(s₁), log1p(-s₁)
    lstar = median(l₁)
    a₁, a₂ = l₁ .- lstar, l₂ .- lstar
    logr = 0.0
    for iteration in 1:maxiter
        lognumerator = logsumexp(a₂ .- logaddexp.(logs₁ .+ a₂, logs₂ + logr)) - log(N₂)
        logdenominator = logsumexp(.-logaddexp.(logs₁ .+ a₁, logs₂ + logr)) - log(N₁)
        logrnew = lognumerator - logdenominator
        # The relative change |r_new − r|/r_new, as in the R package's default criterion
        change = abs(expm1(logr - logrnew))
        logr = logrnew
        change < tol && return logr + lstar, iteration, true
    end
    return logr + lstar, maxiter, false
end

Base.show(io::IO, e::BridgeEstimate) = print(io, "BridgeEstimate(log marginal likelihood = ",
    round(e.logmarglik; digits = 3), ", NSE = ", round(e.nse; sigdigits = 2), ")")
