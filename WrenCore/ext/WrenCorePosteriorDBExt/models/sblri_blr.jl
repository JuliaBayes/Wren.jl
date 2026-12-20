# PosteriorDB: sblri-blr
module SblriBLR

using PosteriorDB
using WrenCore: @wren
using WrenDists

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, "sblri-blr")))
end

@wren function sblri_blr(y, X, D)
    @iid beta ~ Normal(0.0, 10.0) size=D
    sigma ~ HalfNormal(0.0, 10.0)
    mu = X * beta
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(mu[i], sigma)
    end
    return nothing
end

const model = let
    X = data["X"]
    sblri_blr(data["y"], X, data["D"])
end

end
