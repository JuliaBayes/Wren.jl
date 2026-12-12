# PosteriorDB: sesame_data-sesame_one_pred_a
module Sesame

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "sesame_data-sesame_one_pred_a")),
    )
end

@wren function sesame_one_pred_a(encouraged, watched)
    @iid beta ~ WD.Flat() size=2
    sigma ~ WD.PositiveFlat()
    mu = beta[1] .+ beta[2] .* encouraged
    @batch for i in eachindex(watched)
        @observe watched[i] ~ WD.Normal(mu[i], sigma)
    end
    return nothing
end

const model = sesame_one_pred_a(data["encouraged"], data["watched"])

end
