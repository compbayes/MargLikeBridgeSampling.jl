# Changelog

## [0.1.1] - 2026-12-24
### Added
- `pairednse(coefficients, estimates)`: the NSE of a linear combination of estimates from runs
  with common random numbers, from the paired proposal and posterior draws. `BridgeEstimate`
  gains the fields `s₁` and `lags`, and the NSE of a single estimate is computed by the same
  code (`errorterms` and `termsnse` replace `relativemse`).

## [0.1.0] - 2026-12-20
### Added
- Package skeleton: module, tests, CI, CompatHelper, TagBot, the documentation setup and the plan
- Authors and contributors in the README and docs
- `bridgesampling` and `BridgeEstimate`: iterative optimal bridge sampling (Meng and Wong, 1996)
  on the log scale, from a matrix of posterior draws and a log posterior function
- `NormalProposal` and `fitproposal`: a multivariate normal proposal fitted to the draws
- Split chain (default): the proposal is fitted to the first half of the draws and the bridge is
  evaluated at the second half
- The numerical standard error (`nse` in `BridgeEstimate`): the relative mean squared error of
  Frühwirth-Schnatter (2004), with the spectral density at frequency zero from an autoregression
  (as `coda::spectrum0.ar`), or Newey–West with `lags`
- Effective sample size weights in the bridge function (`ess = true`, default), as in the R
  package bridgesampling
- `notes/m3-compare-references/`: comparison with the R package bridgesampling and
  sqwayer/BridgeSampling.jl
- `notes/r-bridgesampling-error-measures/`: a note on the bug in `error_measures()` of the R
  package bridgesampling, with an R-only reproduction
- Documentation: a method page; examples of a linear regression with a Gibbs sampler and of a
  logistic regression with HMC draws from AdvancedHMC; a usage example in the README and on the
  home page
