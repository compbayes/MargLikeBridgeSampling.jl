@testset "spectral density at frequency zero" begin
    rng = Xoshiro(7)
    iid = randn(rng, 100_000)
    @test MargLikeBridgeSampling.longrunvariance(iid, 10) ≈ 1 atol = 0.05
    @test MargLikeBridgeSampling.arspectrum0(iid) ≈ 1 atol = 0.05

    # AR(1) with φ = 0.9 and unit innovations: 2πS(0) = 1/(1 − φ)² = 100.
    ar1 = zeros(100_000)
    for t in 2:length(ar1)
        ar1[t] = 0.9 * ar1[t-1] + randn(rng)
    end
    @test MargLikeBridgeSampling.arspectrum0(ar1) ≈ 100 rtol = 0.15
    @test MargLikeBridgeSampling.longrunvariance(ar1, 200) ≈ 100 rtol = 0.15
    # Ten lags are far too few for this chain.
    @test MargLikeBridgeSampling.longrunvariance(ar1, 10) < 50
    @test MargLikeBridgeSampling.arspectrum0(fill(2.0, 10)) == 0
end

@testset "effective sample size" begin
    rng = Xoshiro(9)
    # AR(1) with φ: ESS ≈ n (1 − φ)/(1 + φ), and the median over the columns is taken.
    n = 50_000
    draws = zeros(n, 3)
    for t in 2:n
        draws[t, :] = [0.0, 0.5, 0.9] .* draws[t-1, :] + randn(rng, 3)
    end
    @test MargLikeBridgeSampling.effectivesize(draws) ≈ n / 3 rtol = 0.1
    @test MargLikeBridgeSampling.effectivesize(fill(1.0, 100, 2)) == 100
end

@testset "NSE over replications" begin
    # The reported NSE against the sd of the estimates over independent replications, for iid
    # draws and for autocorrelated random walk Metropolis draws (see notes/m3-compare-references
    # for more models and samplers).
    rng = Xoshiro(8)
    X = [ones(50) randn(rng, 50, 2)]
    model = nig_model(X * [1.0, -0.5, 2.0] + 0.7 * randn(rng, 50), X)
    for draws in (n -> model.posteriordraws(rng, n), n -> mcmcdraws(rng, model, n),
                  n -> mcmcdraws(rng, model, n; scale = 0.3))
        estimates = [bridgesampling(rng, draws(4000), model.logposterior) for _ in 1:150]
        logml = [e.logmarglik for e in estimates]
        ratio = mean(e.nse for e in estimates) / std(logml)
        @test 0.7 < ratio < 1.35
        @test abs(mean(logml) - model.logmarglik) < 4 * std(logml) / sqrt(150)
    end
end

@testset "pairednse: estimates from common random numbers" begin
    # The PML log p(y) − log p(y₁:₄₉) in a regression with n = 50. Every run starts from the
    # same random number state.
    rng = Xoshiro(8)
    X = [ones(50) randn(rng, 50, 2)]
    y = X * [1.0, -0.5, 2.0] + 0.7 * randn(rng, 50)
    full, training = nig_model(y, X), nig_model(y[1:49], X[1:49, :])
    pair(sampler, seed) = [let runrng = Xoshiro(seed)
                               bridgesampling(runrng, sampler(runrng, model), model.logposterior)
                           end for model in (full, training)]

    e = first(pair((rng, model) -> model.posteriordraws(rng, 2000), 1))
    @test pairednse([1], [e]) ≈ e.nse

    # Random walk Metropolis takes the same random numbers in every run, so the runs stay in
    # step: the paired NSE matches the spread of the differences
    long = full.posteriordraws(Xoshiro(0), 10_000)
    θ₀, Σ = vec(mean(long; dims = 1)), cov(long)
    rwm(rng, model) = rwmetropolis(rng, model.logposterior, θ₀, Σ, 2000)
    pairs = [pair(rwm, s) for s in 1:150]
    differences = [f.logmarglik - t.logmarglik for (f, t) in pairs]
    paired = sqrt(mean(pairednse([1, -1], p)^2 for p in pairs))
    independent = sqrt(mean(f.nse^2 + t.nse^2 for (f, t) in pairs))
    @test paired ≈ std(differences) rtol = 0.2
    @test paired < 0.8 * independent                   # measured: 1.6 times smaller

    # Exact draws of σ² use a gamma sampler with a rejection step, which occasionally takes
    # more random numbers in one run. Those runs fall out of step and have much larger errors,
    # so the errors are heavy tailed, and a comparison of mean squares depends on a few runs.
    # Instead, each error is standardized by its own paired NSE: the runs that fall out of step
    # also get a larger NSE (measured over 300 runs: root mean square of the standardized
    # errors 0.96, none beyond 3).
    pairs = [pair((rng, model) -> model.posteriordraws(rng, 2000), s) for s in 1:150]
    exact = full.logmarglik - training.logmarglik
    z = [(f.logmarglik - t.logmarglik - exact) / pairednse([1, -1], [f, t]) for (f, t) in pairs]
    @test 0.7 < sqrt(mean(abs2, z)) < 1.4
    @test maximum(abs, z) < 4
    # In a typical run, the paired NSE is far below the NSE of independent runs
    @test median(pairednse([1, -1], p) for p in pairs) <
          median(hypot(f.nse, t.nse) for (f, t) in pairs) / 10

    @test_throws ArgumentError pairednse([1], [e, e])
    short = bridgesampling(Xoshiro(1), full.posteriordraws(Xoshiro(1), 1000), full.logposterior)
    @test_throws ArgumentError pairednse([1, -1], [e, short])
    newey = bridgesampling(Xoshiro(1), full.posteriordraws(Xoshiro(1), 2000), full.logposterior;
        lags = 10)
    @test_throws ArgumentError pairednse([1, -1], [e, newey])
end
