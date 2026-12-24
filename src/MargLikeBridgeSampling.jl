"""
    MargLikeBridgeSampling

Estimation of the marginal likelihood from posterior draws by iterative bridge sampling
(Meng and Wong, 1996), as in

Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U., Marsman, M., Leslie, D. S.,
Forster, J. J., Wagenmakers, E.-J. and Steingroever, H. (2017). A tutorial on bridge sampling.
Journal of Mathematical Psychology, 81, 80–97.

The draws can come from any MCMC sampler. They are on the unconstrained scale, and the log
posterior includes the log Jacobian of the transformation.
"""
module MargLikeBridgeSampling

using Distributions: MvNormal, logpdf
using LinearAlgebra: Symmetric, dot
using LogExpFunctions: logaddexp, logsumexp
using Random: AbstractRNG, default_rng
using Statistics: cov, mean, median, var

include("proposals.jl")
export Proposal, NormalProposal, fitproposal

include("bridge.jl")
export bridgesampling, BridgeEstimate

include("nse.jl")
export pairednse

end
