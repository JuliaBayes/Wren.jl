# PosteriorDB: nes_logit_data-nes_logit_model
module NESLogit

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "nes_logit_data-nes_logit_model")),
    )
end

@wren function nes_logit_model(income, vote)
    alpha ~ WD.Flat()
    beta ~ WD.Flat()
    logit_p = alpha .+ beta .* income
    @batch for i in eachindex(vote)
        @observe vote[i] ~ WD.BernoulliLogit(logit_p[i])
    end
    return nothing
end

const model = nes_logit_model(data["income"], data["vote"])

end
