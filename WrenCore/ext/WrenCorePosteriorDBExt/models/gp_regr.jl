# PosteriorDB: gp_pois_regr-gp_regr and gp_pois_regr-gp_pois_regr. Both use the same
# dataset; gp_regr is a Gaussian process regression on `y` and gp_pois_regr is a latent
# Gaussian process with Poisson observations `k`.
module GPRegr

using PosteriorDB
using LinearAlgebra: Symmetric, I, cholesky, issuccess
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "gp_pois_regr-gp_regr")),
    )
end

@wren function gp_regr_model(y, dist_sq, N)
    rho ~ WD.Gamma(25.0, 1 / 4)
    alpha ~ WD.HalfNormal(0.0, 2.0)
    sigma ~ WD.HalfNormal(0.0, 1.0)
    covariance = alpha^2 .* exp.(-0.5 .* dist_sq ./ rho^2) + sigma * I
    # For extreme parameter values (e.g. large rho and tiny sigma) the covariance matrix
    # isn't numerically positive definite. Like Stan, give those values zero density
    # instead of throwing an error.
    chol = cholesky(Symmetric(covariance); check=false)
    if issuccess(chol)
        @observe y ~ WD.MvNormalScale(zeros(N), chol.L)
    else
        @addloglikelihood -Inf
    end
    return nothing
end

@wren function gp_pois_regr_model(k, dist_sq, N)
    rho ~ WD.Gamma(25.0, 1 / 4)
    alpha ~ WD.HalfNormal(0.0, 2.0)
    @iid f_tilde ~ WD.Normal(0.0, 1.0) size=N
    covariance = alpha^2 .* exp.(-0.5 .* dist_sq ./ rho^2) + 1e-10 * I
    chol = cholesky(Symmetric(covariance); check=false)
    if issuccess(chol)
        @track f = chol.L * f_tilde
        @batch for i in eachindex(k)
            @observe k[i] ~ WD.PoissonLog(f[i])
        end
    else
        @addloglikelihood -Inf
    end
    return nothing
end

const dist_sq = (data["x"] .- data["x"]') .^ 2
const gp_regr = gp_regr_model(data["y"], dist_sq, data["N"])
const gp_pois_regr = gp_pois_regr_model(data["k"], dist_sq, data["N"])

end
