# PosteriorDB: dugongs_data-dugongs_model
module Dugongs

using PosteriorDB
using LogExpFunctions: logit
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "dugongs_data-dugongs_model")),
    )
end

@wren function dugongs_model(x, Y)
    alpha ~ WD.Normal(0.0, 1000.0)
    beta ~ WD.Normal(0.0, 1000.0)
    lambda ~ WD.Uniform(0.5, 1.0)
    tau ~ WD.Gamma(0.0001, 1 / 0.0001)
    @track sigma = 1 / sqrt(tau)
    @track U3 = logit(lambda)
    m = alpha .- beta .* lambda .^ x
    @batch for i in eachindex(Y)
        @observe Y[i] ~ WD.Normal(m[i], sigma)
    end
    return nothing
end

const model = dugongs_model(data["x"], data["Y"])

end
