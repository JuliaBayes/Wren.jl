# PosteriorDB: butterfly-multi_occupancy
# Deviations: like Mh, the detections are observed directly and the remaining terms are
# added with `@addloglikelihood`. `uv1` and `uv2` are combined into a 2×S matrix `uv`.
module Butterfly

using PosteriorDB
using LogExpFunctions: log1pexp, logaddexp
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "butterfly-multi_occupancy")),
    )
end

@wren function multi_occupancy_model(x, species, n_detected, J, K, n, S)
    alpha ~ WD.Cauchy(0.0, 2.5)
    beta ~ WD.Cauchy(0.0, 2.5)
    Omega ~ WD.Beta(2.0, 2.0)
    rho_unit ~ WD.Beta(2.0, 2.0)
    @track rho_uv = 2 * rho_unit - 1
    @iid sigma_uv ~ WD.HalfCauchy(0.0, 2.5) size=2
    # Cholesky factor of the covariance matrix of (uv[1, i], uv[2, i])
    L = [
        sigma_uv[1] zero(rho_uv)
        sigma_uv[2]*rho_uv sigma_uv[2]*sqrt(1 - rho_uv^2)
    ]
    @iid uv ~ WD.MvNormalScale(zeros(2), L) size=S
    @track logit_psi = uv[1, :] .+ alpha
    @track logit_theta = uv[2, :] .+ beta
    # Each detection count x[c] belongs to species species[c].
    logit_theta_detected = logit_theta[species]
    @batch for c in eachindex(x)
        @observe x[c] ~ WD.BinomialLogit(K, logit_theta_detected[c])
    end
    # Log-probability of no detections at a site: either occupied and never detected, or
    # unoccupied.
    lp_unobserved = logaddexp.(
        -log1pexp.(-logit_psi) .- K .* log1pexp.(logit_theta),
        -log1pexp.(logit_psi),
    )
    # The n observed species are available, and occupy the sites where they were detected.
    lp_observed =
        n * log(Omega) +
        sum(n_detected .* -log1pexp.(-logit_psi[1:n])) +
        sum((J .- n_detected) .* lp_unobserved[1:n])
    # The other species are either unavailable, or available but never detected anywhere.
    lp_never_observed = logaddexp.(log1p(-Omega), log(Omega) .+ J .* lp_unobserved[(n+1):S])
    @addloglikelihood lp_observed + sum(lp_never_observed)
    @track E_N = S * Omega
    return nothing
end

const model = let
    X = data["X"]
    detected = findall(>(0), X)
    multi_occupancy_model(
        X[detected],
        [I[1] for I in detected],
        vec(count(>(0), X; dims=2)),
        data["J"],
        data["K"],
        data["n"],
        data["S"],
    )
end

end
