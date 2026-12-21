# error_measures() in the R package bridgesampling (1.2.1) understates the error of log p̂(y).
# Run with: Rscript notes/r-bridgesampling-error-measures/reproduce.R
#
# Normal model with known variance: yᵢ ~ N(μ, 1), μ ~ N(0, 1), n = 20, so log p(y) is known.
# bridge_sampler gets iid posterior draws; over replications we compare the actual sd of the
# estimate of log p(y) with the mean reported error from error_measures(), with the same
# computation without the extra var(f2) factor, and with mcse_logml.

.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({library(bridgesampling); library(coda)})

set.seed(1)
n <- 20
y <- rnorm(n, 0.5, 1)
v <- 1 / (1 + n); m <- v * sum(y)                       # posterior N(m, v)
logml_true <- sum(dnorm(y, 0, 1, log = TRUE)) + 0.5 * log(v) + m^2 / (2 * v)
log_posterior <- function(theta, data) sum(dnorm(y, theta[1], 1, log = TRUE)) +
    dnorm(theta[1], 0, 1, log = TRUE)

# The NSE of log p̂(y) from the relative mean squared error of Frühwirth-Schnatter (2004), with the
# long-run variance of f₂ in the second term, i.e. without the extra var(f₂). With
# x = log(q/g) − log p̂(y) + log(s₁/s₂), f₁ = logistic(x)/s₁ and f₂ = logistic(−x)/s₂, and the
# constants 1/s₁ and 1/s₂ cancel in the relative variances.
corrected_nse <- function(b) {
    npost <- length(b$q11)
    nprop <- length(b$q21)
    shift <- log(npost / nprop) - b$logml
    atproposal <- plogis(b$q21 - b$q22 + shift)
    atposterior <- plogis(b$q12 - b$q11 - shift)
    relvar_proposal <- var(atproposal) / mean(atproposal)^2
    relvar_posterior <- spectrum0.ar(atposterior)$spec / mean(atposterior)^2
    sqrt(relvar_proposal / nprop + relvar_posterior / npost)
}

replications <- 200
ndraws <- 4000
res <- t(replicate(replications, {
    draws <- matrix(rnorm(ndraws, m, sqrt(v)), ncol = 1, dimnames = list(NULL, "mu"))
    b <- bridge_sampler(draws, log_posterior = log_posterior, data = NULL,
                        lb = c(mu = -Inf), ub = c(mu = Inf), silent = TRUE)
    c(logml = b$logml, cv = error_measures(b)$cv, corrected = corrected_nse(b),
      mcse = b$mcse_logml)
}))

sdlogml <- sd(res[, "logml"])
cat(sprintf("bias of log p̂(y):               %9.2e\n", mean(res[, "logml"]) - logml_true))
cat(sprintf("actual sd of log p̂(y):          %9.5f\n", sdlogml))
cat(sprintf("error_measures()$cv / sd:        %9.2f\n", mean(res[, "cv"]) / sdlogml))
cat(sprintf("without the var(f2) factor / sd: %9.2f\n", mean(res[, "corrected"]) / sdlogml))
cat(sprintf("mcse_logml / sd:                 %9.2f\n", mean(res[, "mcse"]) / sdlogml))
