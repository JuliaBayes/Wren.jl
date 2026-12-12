# PosteriorDB: dogs-dogs, dogs-dogs_hierarchical and dogs-dogs_log. All three use the same
# dataset: `y[j, t]` is 1 if dog `j` was shocked on trial `t`.
module Dogs

using PosteriorDB
using LogExpFunctions: logistic
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, "dogs-dogs")))
end

# For each dog and trial, the number of shocks and avoidances on previous trials.
function history(y)
    prev_shock = zeros(Int, size(y))
    prev_avoid = zeros(Int, size(y))
    for t in 2:size(y, 2)
        prev_shock[:, t] .= prev_shock[:, t-1] .+ y[:, t-1]
        prev_avoid[:, t] .= prev_avoid[:, t-1] .+ 1 .- y[:, t-1]
    end
    return prev_shock, prev_avoid
end

@wren function dogs_model(y, n_avoid, n_shock)
    @iid beta ~ WD.Normal(0.0, 100.0) size=3
    @track p = beta[1] .+ beta[2] .* n_avoid .+ beta[3] .* n_shock
    @batch for i in eachindex(y)
        @observe y[i] ~ WD.BernoulliLogit(p[i])
    end
    return nothing
end

@wren function dogs_hierarchical_model(y, prev_shock, prev_avoid)
    a ~ WD.Uniform(0.0, 1.0)
    b ~ WD.Uniform(0.0, 1.0)
    p = a .^ prev_shock .* b .^ prev_avoid
    @batch for i in eachindex(y)
        @observe y[i] ~ WD.Bernoulli(p[i])
    end
    return nothing
end

@wren function dogs_log_model(y, n_avoid, n_shock)
    beta1 ~ WD.Uniform(-100.0, 0.0)
    beta2 ~ WD.Uniform(0.0, 100.0)
    logit_p = beta1 .* n_avoid .+ beta2 .* n_shock
    @batch for i in eachindex(y)
        @observe y[i] ~ WD.BernoulliLogit(logit_p[i])
    end
    @track p = logistic.(logit_p)
    return nothing
end

const dogs, dogs_hierarchical, dogs_log = let
    y = data["y"]
    prev_shock, prev_avoid = history(y)
    y, prev_shock, prev_avoid = vec(y), vec(prev_shock), vec(prev_avoid)
    (
        dogs_model(y, prev_avoid, prev_shock),
        dogs_hierarchical_model(y, prev_shock, prev_avoid),
        dogs_log_model(y, prev_avoid, prev_shock),
    )
end

end
