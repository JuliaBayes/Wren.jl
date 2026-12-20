# PosteriorDB: diamonds-diamonds
module Diamonds

using PosteriorDB
using LinearAlgebra: dot
using Statistics: mean
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, "diamonds-diamonds")))
end

# Xc is the design matrix without the intercept column, with each column centred;
# means_X are the column means before centring.
@wren function diamonds(Y, Xc, means_X, prior_only)
    @iid b ~ WD.Normal(0.0, 1.0) size=size(Xc, 2)
    Intercept ~ WD.TDist(3.0, 8.0, 10.0)
    sigma ~ WD.HalfTDist(3.0, 0.0, 10.0)
    @track b_Intercept = Intercept - dot(means_X, b)
    if !prior_only
        mu = Intercept .+ Xc * b
        @batch for i in eachindex(Y)
            @observe Y[i] ~ WD.Normal(mu[i], sigma)
        end
    end
    return nothing
end

const model = let
    X = Float64.(data["X"][:, 2:end])
    means_X = vec(mean(X; dims=1))
    diamonds(data["Y"], X .- means_X', means_X, Bool(data["prior_only"]))
end

end
