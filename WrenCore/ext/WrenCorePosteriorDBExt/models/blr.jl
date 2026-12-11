# PosteriorDB: sblri-blr and sblrc-blr. Both use the same Stan model with different data.
module BLR

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

load_data(name) = PosteriorDB.load(
    PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)),
)

@wren function blr(y, X, D)
    @iid beta ~ WD.Normal(0.0, 10.0) size=D
    sigma ~ WD.HalfNormal(0.0, 10.0)
    mu = X * beta
    @batch for i in eachindex(y)
        @observe y[i] ~ WD.Normal(mu[i], sigma)
    end
    return nothing
end

const sblri = let
    data = load_data("sblri-blr")
    blr(data["y"], data["X"], data["D"])
end
const sblrc = let
    data = load_data("sblrc-blr")
    blr(data["y"], data["X"], data["D"])
end

end
