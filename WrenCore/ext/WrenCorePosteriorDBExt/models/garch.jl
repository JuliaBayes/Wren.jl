# PosteriorDB: garch-garch11
module Garch

using PosteriorDB
using WrenCore: @wren
using WrenDists

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, "garch-garch11")))
end

@wren function garch11(y, sigma1)
    mu ~ Flat()
    alpha0 ~ PositiveFlat()
    alpha1 ~ Uniform(0.0, 1.0)
    beta1 ~ TruncatedFlat(0.0, 1 - alpha1)
    sigma = zeros(typeof(mu), length(y))
    sigma[1] = sigma1
    for t in 2:length(y)
        sigma[t] = sqrt(alpha0 + alpha1 * (y[t-1] - mu)^2 + beta1 * sigma[t-1]^2)
    end
    @batch for t in eachindex(y)
        @observe y[t] ~ Normal(mu, sigma[t])
    end
    return nothing
end

const model = garch11(data["y"], data["sigma1"])

end
