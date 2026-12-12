# PosteriorDB: arma-arma11
module ARMA

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, "arma-arma11")))
end

@wren function arma11(y)
    mu ~ WD.Normal(0.0, 10.0)
    phi ~ WD.Normal(0.0, 2.0)
    theta ~ WD.Normal(0.0, 2.0)
    sigma ~ WD.HalfCauchy(0.0, 2.5)
    # nu[t] is the prediction for time t, assuming that the error before the first
    # observation is zero.
    nu = similar(y, typeof(mu + phi + theta))
    nu[1] = mu + phi * mu
    for t in 2:length(y)
        nu[t] = mu + phi * y[t-1] + theta * (y[t-1] - nu[t-1])
    end
    @batch for t in eachindex(y)
        @observe y[t] ~ WD.Normal(nu[t], sigma)
    end
    return nothing
end

const model = arma11(data["y"])

end
