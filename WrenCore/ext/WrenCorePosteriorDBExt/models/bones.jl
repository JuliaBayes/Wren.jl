# PosteriorDB: bones_data-bones_model
# Deviations: missing grades (`-1`) are dropped at model construction time rather than
# skipped inside the model loop.
module Bones

using PosteriorDB
using LogExpFunctions: logistic
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "bones_data-bones_model")),
    )
end

@wren function bones_model(grade, child, ind, gamma, delta, ncat, nChild)
    @iid theta ~ WD.Normal(0.0, 36.0) size=nChild
    for n in eachindex(grade)
        j = ind[n]
        # Q[k] is the probability that the grade is greater than k. The middle categories'
        # probabilities Q[k - 1] - Q[k] are computed without the subtraction, which loses
        # precision when both are close to 1.
        eta = delta[j] .* (theta[child[n]] .- gamma[j, 1:(ncat[j]-1)])
        Q = logistic.(eta)
        Q_complement = logistic.(.-eta)
        middle = Q[1:(end-1)] .* Q_complement[2:end] .* .-expm1.(diff(eta))
        @observe grade[n] ~ WD.Categorical([Q_complement[1]; middle; Q[end]])
    end
    return nothing
end

const model = let
    grade = data["grade"]
    observed = findall(!=(-1), grade)
    bones_model(
        grade[observed],
        [I[1] for I in observed],
        [I[2] for I in observed],
        data["gamma"],
        data["delta"],
        data["ncat"],
        data["nChild"],
    )
end

end
