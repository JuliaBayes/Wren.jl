# PosteriorDB: Survey_data-Survey_model. The number of people `n` is unknown and uniform on
# `1:nmax`, so the likelihood marginalises over it.
module Survey

using PosteriorDB
using LogExpFunctions: logsumexp, softmax
using WrenCore: @wren, logdensityof
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "Survey_data-Survey_model")),
    )
end

@wren function survey_model(k, nmax)
    theta ~ WD.Uniform(0.0, 1.0)
    # Only n >= maximum(k) people could have produced the returns k.
    ns = maximum(k):nmax
    lp_returns = logdensityof.(WD.Binomial.(ns', theta), k)
    lp_possible = log(1 / nmax) .+ vec(sum(lp_returns; dims=1))
    @addloglikelihood logsumexp(lp_possible)
    # lp_parts[n] is the log-probability of n people and the observed returns k.
    @track lp_parts = [fill(-Inf, first(ns) - 1); lp_possible]
    @track prob_n = softmax(lp_parts)
    return nothing
end

const model = survey_model(data["k"], data["nmax"])

end
