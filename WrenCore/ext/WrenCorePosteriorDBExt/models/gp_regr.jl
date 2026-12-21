# PosteriorDB: gp_pois_regr-gp_regr
module GPRegr

using PosteriorDB
using LinearAlgebra: Symmetric, I, cholesky, issuccess
using WrenCore: @wren
using WrenDists

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "gp_pois_regr-gp_regr")),
    )
end

@wren function gp_regr(y, dist_sq, N)
    rho ~ Gamma(25.0, 1 / 4)
    alpha ~ HalfNormal(0.0, 2.0)
    sigma ~ HalfNormal(0.0, 1.0)
    covariance = alpha^2 .* exp.(-0.5 .* dist_sq ./ rho^2) + sigma * I
    # For extreme parameter values (e.g. large rho and tiny sigma) the covariance matrix
    # isn't numerically positive definite. Like Stan, give those values zero density
    # instead of throwing an error.
    chol = cholesky(Symmetric(covariance); check=false)
    if issuccess(chol)
        @observe y ~ MvNormalScale(zeros(N), chol.L)
    else
        @addloglikelihood -Inf
    end
    return nothing
end

const model = let
    x = data["x"]
    y = data["y"]
    gp_regr(y, (x .- x') .^ 2, data["N"])
end

end
