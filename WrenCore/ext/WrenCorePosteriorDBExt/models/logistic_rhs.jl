# PosteriorDB: ovarian-logistic_regression_rhs and prostate-logistic_regression_rhs. Both
# use the same Stan model (logistic regression with a regularised horseshoe prior).
module LogisticRHS

using PosteriorDB
using WrenCore: @wren, logdensityof
using WrenDists: WrenDists as WD

load_data(name) = PosteriorDB.load(
    PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)),
)

@wren function logistic_regression_rhs(
    y,
    x,
    scale_icept,
    scale_global,
    nu_global,
    nu_local,
    slab_scale,
    slab_df,
)
    d = size(x, 2)
    beta0 ~ WD.Normal(0.0, scale_icept)
    @iid z ~ WD.Normal(0.0, 1.0) size=d
    tau ~ WD.HalfTDist(nu_global, 0.0, 2 * scale_global)
    @iid lambda ~ WD.HalfTDist(nu_local, 0.0, 1.0) size=d
    caux ~ WD.InverseGamma(0.5 * slab_df, 0.5 * slab_df)
    # c is the slab scale and lambda_tilde the 'truncated' local shrinkage parameter.
    @track beta = let c = slab_scale * sqrt(caux)
        lambda_tilde = sqrt.(c^2 .* lambda .^ 2 ./ (c^2 .+ tau^2 .* lambda .^ 2))
        z .* lambda_tilde .* tau
    end
    @track f = beta0 .+ x * beta
    @batch for i in eachindex(y)
        @observe y[i] ~ WD.BernoulliLogit(f[i])
    end
    @track log_lik = logdensityof.(WD.BernoulliLogit.(f), y)
    return nothing
end

function logistic_regression_rhs(data::AbstractDict)
    return logistic_regression_rhs(
        data["y"],
        Float64.(data["x"]),
        data["scale_icept"],
        data["scale_global"],
        data["nu_global"],
        data["nu_local"],
        data["slab_scale"],
        data["slab_df"],
    )
end

const ovarian = logistic_regression_rhs(load_data("ovarian-logistic_regression_rhs"))
const prostate = logistic_regression_rhs(load_data("prostate-logistic_regression_rhs"))

end
