# The NSE is the square root of the relative mean squared error of the bridge sampling estimate
# of p(y) (Frühwirth-Schnatter, 2004; Gronau et al., 2017, eq. 17), which is approximately the
# variance of log p̂(y):
#
#   RE² = Var_g(f₁)/(N₂ E_g(f₁)²) + ρ_f₂(0) Var_post(f₂)/(N₁ E_post(f₂)²),
#
# with f₁ = p̂(θ | y)/(s₁ p̂(θ | y) + s₂ g(θ)) at the proposal draws,
# f₂ = g(θ)/(s₁ p̂(θ | y) + s₂ g(θ)) at the posterior draws, p̂(θ | y) = q(θ)/p̂(y), and ρ_f₂(0)
# the normalized spectral density of f₂ at frequency zero, so that ρ_f₂(0) Var(f₂) = 2πS_f₂(0)
# is the long-run variance of f₂. (The R package bridgesampling multiplies the unnormalized
# 2πS_f₂(0) by Var(f₂) once more.) The approximation holds for any weights s₁ and s₂ = 1 − s₁
# in the bridge function, so also for the effective sample size weights.
#
# It comes from the delta method: p̂(y) is the ratio of a mean of f₁ over the proposal draws
# and a mean of f₂ over the posterior draws (times p̂(y)), so to first order
#
#   log p̂(y) − log p(y) ≈ mean(f₁/E(f₁)) − mean(f₂/E(f₂)),
#
# a mean over the proposal draws minus a mean over the posterior draws, which are independent.
# errorterms returns these terms, and termsnse the standard error of the difference of their
# means.

# The terms f₁/E(f₁) at the proposal draws and f₂/E(f₂) at the posterior draws. Both f's are
# bounded, by 1/s₁ and 1/s₂, and are computed from the log density ratios without overflow.
function errorterms(l₁, l₂, logml, s₁)
    logs₁, logs₂ = log(s₁), log1p(-s₁)
    f₁ = [exp(x - logaddexp(logs₁ + x, logs₂)) for x in l₂ .- logml]
    f₂ = [exp(-logaddexp(logs₁ + x, logs₂)) for x in l₁ .- logml]
    return (proposal = f₁ ./ mean(f₁), posterior = f₂ ./ mean(f₂))
end

errorterms(e::BridgeEstimate) = errorterms(e.l₁, e.l₂, e.logmarglik, e.s₁)

# The standard error of mean(terms.proposal) − mean(terms.posterior): the proposal draws are
# independent, and the posterior draws autocorrelated.
termsnse(terms, lags) = sqrt(var(terms.proposal) / length(terms.proposal) +
                             spectrum0(terms.posterior, lags) / length(terms.posterior))

"""
    pairednse(coefficients, estimates::AbstractVector{<:BridgeEstimate})

The numerical standard error of the linear combination `∑ₖ cₖ log p̂ₖ` of estimates from runs
with common random numbers: every run started from the same random number state, so that
posterior draw `i` of one run and posterior draw `i` of another used the same random numbers,
and likewise for the proposal draws. Their errors are then correlated, and the NSEs of the
estimates do not add.

To first order, the error of each estimate is the mean of one term per proposal draw minus the
mean of one term per posterior draw (see the Method page). The combination is formed draw by
draw for each kind of draw, and the NSE is the standard error of the difference of the two
means, with the same spectral density estimate (`lags`) as the estimates' own NSEs. This is the
standard error of the mean of paired differences. For one estimate and `coefficients = [1]`, it
is the estimate's own `nse`.

The estimates need the same numbers of posterior and proposal draws and the same `lags`. The
NSE assumes that the paired terms are correlated only at short lags. If the runs fall out of
step, for example because a rejection sampler takes more random numbers in one of them, the
NSE can overstate the error, up to the NSE of independent runs.

# Examples
The PML `log p̂(y) − log p̂(y_train)` from the same random number state:
```julia
function estimate(y)          # every run starts from the same state of rng
    runrng = copy(rng)
    return bridgesampling(runrng, sampler(runrng, y), θ -> logposterior(θ, y))
end
pairednse([1, -1], [estimate(y), estimate(y_train)])
```
"""
function pairednse(coefficients, estimates::AbstractVector{<:BridgeEstimate})
    length(coefficients) == length(estimates) ||
        throw(ArgumentError("there must be one coefficient per estimate"))
    allequal(length(e.l₁) for e in estimates) && allequal(length(e.l₂) for e in estimates) ||
        throw(ArgumentError("the estimates must have the same numbers of draws"))
    allequal(e.lags for e in estimates) ||
        throw(ArgumentError("the estimates must have the same lags"))
    terms = errorterms.(estimates)
    combined = (proposal = sum(c * t.proposal for (c, t) in zip(coefficients, terms)),
                posterior = sum(c * t.posterior for (c, t) in zip(coefficients, terms)))
    return termsnse(combined, first(estimates).lags)
end

# Newey–West estimate of 2πS(0), the spectral density of x at frequency zero, with Bartlett
# weights and `lags` lags (as in MargLikeGibbsOutput). For independent draws it estimates the
# variance of x. With a fixed number of lags it understates 2πS(0) for slowly mixing chains.
function longrunvariance(x, lags)
    e = x .- mean(x)
    γ(s) = dot(view(e, 1+s:length(e)), view(e, 1:length(e)-s)) / length(e)
    return γ(0) + 2 * sum(s -> (1 - s / (lags + 1)) * γ(s), 1:min(lags, length(e) - 1); init = 0.0)
end

# The spectral density at frequency zero, 2πS(0), from an autoregression fitted by Yule–Walker
# with the order chosen by AIC up to ⌊10 log₁₀ n⌋, as `spectrum0.ar` in the R package coda:
# σ²/(1 − ∑ᵢ φᵢ)², where σ² is the innovation variance. The Levinson–Durbin recursion gives the
# fits of all orders from the autocovariances.
function arspectrum0(x)
    n = length(x)
    maxorder = min(n - 1, floor(Int, 10 * log10(n)))
    e = x .- mean(x)
    γ = [dot(view(e, 1+s:n), view(e, 1:n-s)) / n for s in 0:maxorder]
    γ[1] > 0 || return 0.0
    φ = zeros(0)
    v = γ[1]
    best = (aic = n * log(v), φ = φ, v = v)
    for k in 1:maxorder
        κ = (γ[k+1] - sum(φ[i] * γ[k+1-i] for i in 1:k-1; init = 0.0)) / v
        φ = [φ .- κ .* reverse(φ); κ]
        v *= 1 - κ^2
        v > 0 || break
        aic = n * log(v) + 2k
        aic < best.aic && (best = (; aic, φ, v))
    end
    order = length(best.φ)
    σ² = best.v * n / (n - (order + 1))
    return σ² / (1 - sum(best.φ; init = 0.0))^2
end

# 2πS(0) by Newey–West with `lags` lags, or from an autoregression for `lags = nothing`.
spectrum0(x, lags::Integer) = longrunvariance(x, lags)
spectrum0(x, ::Nothing) = arspectrum0(x)

# The effective sample size of the draws, n Var(x)/2πS(0), with the AR spectral density, for
# each column, and its median over the columns, as `median(coda::effectiveSize(draws))` in the R
# package bridgesampling. It falls back to the number of draws if it is not positive and finite,
# for example for constant draws.
function effectivesize(draws::AbstractMatrix)
    n = size(draws, 1)
    neff = median(n * var(x) / arspectrum0(x) for x in eachcol(draws))
    return isfinite(neff) && neff > 0 ? neff : float(n)
end
