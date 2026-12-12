# PosteriorDB: rstan_downloads-prophet
# Deviations: only the linear trend is implemented, since that's what the dataset uses.
module Prophet

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "rstan_downloads-prophet")),
    )
end

# A[i, j] is 1 if time t[i] is after the j-th changepoint, else 0.
@wren function prophet(y, t, t_change, A, X, sigmas, tau, s_a, s_m)
    k ~ WD.Normal(0.0, 5.0)
    m ~ WD.Normal(0.0, 5.0)
    @iid delta ~ WD.Laplace(0.0, tau) size=length(t_change)
    sigma_obs ~ WD.HalfNormal(0.0, 0.5)
    beta = zeros(length(sigmas))
    @batch for j in eachindex(sigmas)
        beta[j] ~ WD.Normal(0.0, sigmas[j])
    end
    trend = (k .+ A * delta) .* t .+ (m .+ A * (-t_change .* delta))
    mu = trend .* (1 .+ X * (beta .* s_m)) .+ X * (beta .* s_a)
    @batch for i in eachindex(y)
        @observe y[i] ~ WD.Normal(mu[i], sigma_obs)
    end
    return nothing
end

const model = let
    # Both t and t_change are sorted.
    t, t_change = data["t"], data["t_change"]
    A = Float64.(t .>= t_change')
    prophet(
        data["y"],
        t,
        t_change,
        A,
        data["X"],
        Float64.(data["sigmas"]),
        data["tau"],
        data["s_a"],
        data["s_m"],
    )
end

end
