# `error_measures()` in R's bridgesampling understates the error

This bug is in the CRAN package [bridgesampling](https://CRAN.R-project.org/package=bridgesampling),
version 1.2.1 (Gronau, Singmann and Wagenmakers), in the internal function
`bridgesampling:::error_measures.bridge`. It came up in the comparison of milestone 3
([`../m3-compare-references`](../m3-compare-references), finding 4). It has not been reported
upstream.

## Summary

`error_measures()` multiplies the spectral density of `f₂` at frequency zero by `var(f₂)`. The
spectral density from `coda::spectrum0.ar` is already the long-run variance of `f₂`, so the
variance is counted twice. Because `var(f₂)` is well below 1 for a reasonable proposal, the
posterior term of the relative MSE is too small. The reported error is then too small, even for
iid posterior draws.

Over 15 settings (5 conjugate models; iid draws and two random-walk Metropolis samplers), the
reported error is 0.46–0.74 of the actual sd of log p̂(y). The other error measure in the same
package, `mcse_logml` from the iterative scheme, is computed correctly.

`error_measures()` is what `summary()` of a bridge object prints as the "approximate percentage
error". Users of bridgesampling therefore see an error estimate that is about half to
three quarters of the actual Monte Carlo error.

## The code

Quoted from `error_measures.bridge` in bridgesampling 1.2.1 (Gronau, Singmann and Wagenmakers;
GPL ≥ 2), with our comments added. The quote is not covered by the MIT license of this repository.

```r
f1 <- as.numeric(p_g/(s1 * p_g + s2 * g_g))      # at the proposal draws
f2 <- as.numeric(g_p/(s1 * p_p + s2 * g_p))      # at the posterior draws
rho_f2 <- spectrum0.ar(f2)$spec
term1 <- 1/N2 * var(f1)/mean(f1)^2
term2 <- rho_f2/N1 * var(f2)/mean(f2)^2          # <- var(f2) counted twice
re2 <- term1 + term2
cv <- sqrt(re2)
```

## Why it is wrong

Gronau et al. (2017) give the relative MSE of Frühwirth-Schnatter (2004) as

    RE² ≈ Var(f₁) / (N₂ E[f₁]²) + ρ_f₂(0) Var(f₂) / (N₁ E[f₂]²),

where `ρ_f₂(0)` is the normalized spectral density of `f₂` at frequency zero. It corrects for
autocorrelation and equals 1 for iid draws, so `ρ_f₂(0) Var(f₂)` is the long-run variance of
`f₂`.

`coda::spectrum0.ar(f2)$spec` is the unnormalized spectral density at zero, `2πS_f₂(0)`. That is
already the long-run variance, and for iid draws it equals `var(f2)` rather than 1. With this in
place of `ρ_f₂(0)`, the second term becomes

    Var(f₂)² τ / (N₁ E[f₂]²)   instead of   Var(f₂) τ / (N₁ E[f₂]²),

where `τ` is the integrated autocorrelation time.

`p` is normalized by the estimated marginal likelihood, so `f₂ = g/(s₁p + s₂g)` is close to 1
wherever the proposal `g` is close to the posterior. Its variance is small, and the better the
proposal, the smaller it is. The second term is scaled down by that factor and the first term is
unaffected. That is why the reported error is too small but not close to zero.

## Two minor points

- **Weights.** The function recomputes `s1 = N1/(N1 + N2)`. With its default
  `use_neff = TRUE`, `bridge_sampler`'s iteration uses `s1 = ESS/(ESS + N2)` instead, so the
  error is evaluated at weights the estimate did not use.
- **Agreement with `mcse_logml`.** The iterative scheme computes `var_deni` as
  `var(deni) n / ESS(deni)`. Since `coda::effectiveSize` is `n var / spectrum0.ar`, this is the
  AR spectral density of `deni`, which is `f₂`. So `mcse_logml` is the same Frühwirth-Schnatter
  approximation without the extra `var(f₂)`.

## The fix

Drop the `var(f2)` factor:

```r
term2 <- rho_f2/N1 / mean(f2)^2
```

Ideally, also use the `s1` that the iteration used.

## Reproduction in R alone

[`reproduce.R`](reproduce.R) runs `bridge_sampler` on a normal model with known variance and a
known log marginal likelihood. It uses 200 replications of 4000 iid posterior draws and takes
about 15 seconds:

    Rscript notes/r-bridgesampling-error-measures/reproduce.R

Output (R 4.6.2, bridgesampling 1.2.1):

    bias of log p̂(y):               -6.28e-05
    actual sd of log p̂(y):            0.00047
    error_measures()$cv / sd:             0.62
    without the var(f2) factor / sd:      0.89
    mcse_logml / sd:                      0.89

Without the extra factor, the error agrees with `mcse_logml` and is close to the actual sd.

## Across models and samplers

These results come from section 2 of `../m3-compare-references/output/results.txt`: 200
replications of 10 000 draws. "R FS" is `error_measures()`; "R mcse" is `mcse_logml`. Both are
divided by the actual sd of R's estimate.

| model             | draws    | R FS | R mcse |
|-------------------|----------|-----:|-------:|
| normal            | iid      | 0.59 |   0.83 |
| normal            | RWM      | 0.50 |   0.91 |
| normal            | slow RWM | 0.51 |   0.92 |
| NIG               | iid      | 0.74 |   1.02 |
| NIG               | RWM      | 0.49 |   0.94 |
| NIG               | slow RWM | 0.52 |   0.94 |
| NIG regression    | iid      | 0.65 |   0.90 |
| NIG regression    | RWM      | 0.53 |   1.02 |
| NIG regression    | slow RWM | 0.62 |   0.96 |
| exponential–gamma | iid      | 0.68 |   0.94 |
| exponential–gamma | RWM      | 0.54 |   0.97 |
| exponential–gamma | slow RWM | 0.47 |   0.91 |
| NB–beta           | iid      | 0.71 |   1.02 |
| NB–beta           | RWM      | 0.54 |   0.98 |
| NB–beta           | slow RWM | 0.46 |   0.83 |

MargLikeBridgeSampling's NSE uses the corrected term and the ESS weights. It equals
`mcse_logml` in every setting.

## References

- Frühwirth-Schnatter, S. (2004). Estimating marginal likelihoods for mixture and Markov
  switching models using bridge sampling techniques. *The Econometrics Journal* 7, 143–167.
- Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U., Marsman, M., Leslie, D. S.,
  Forster, J. J., Wagenmakers, E.-J. and Steingroever, H. (2017). A tutorial on bridge
  sampling. *Journal of Mathematical Psychology* 81, 80–97.
- Gronau, Q. F., Singmann, H. and Wagenmakers, E.-J. (2020). bridgesampling: An R package for
  estimating normalizing constants. *Journal of Statistical Software* 92(10).
