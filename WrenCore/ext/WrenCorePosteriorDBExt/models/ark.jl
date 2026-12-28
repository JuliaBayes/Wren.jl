# https://github.com/stan-dev/posteriordb/blob/master/posterior_database/models/stan/arK.stan

module ArK

using PosteriorDB
using WrenCore: @wren
using WrenDists

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, "arK-arK")))
end

@wren function ark_model(y, lags, K)
    alpha ~ Normal(0.0, 10.0)
    @iid beta ~ Normal(0.0, 10.0) size=K
    sigma ~ HalfCauchy(0.0, 2.5)
    mu = alpha .+ lags * beta
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(mu[i], sigma)
    end
end

const model = let
    K = data["K"]
    T = data["T"]
    series = data["y"]
    # Row t of `lags` holds the K values preceding observation t.
    lags = [series[t-k] for t in (K+1):T, k in 1:K]
    ark_model(series[(K+1):T], lags, K)
end

end
