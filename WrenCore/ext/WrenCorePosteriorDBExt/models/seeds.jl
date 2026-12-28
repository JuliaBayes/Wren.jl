# PosteriorDB: seeds_data-seeds_model, seeds_data-seeds_centered_model,
# seeds_data-seeds_stanified_model. All three use the same dataset.
module Seeds

using PosteriorDB
using Statistics: mean
using WrenCore: @wren
using WrenDists

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "seeds_data-seeds_model")),
    )
end

@wren function seeds_model(n, N, x1, x2)
    alpha0 ~ Normal(0.0, 1000.0)
    alpha1 ~ Normal(0.0, 1000.0)
    alpha2 ~ Normal(0.0, 1000.0)
    alpha12 ~ Normal(0.0, 1000.0)
    tau ~ Gamma(0.001, 1 / 0.001)
    @track sigma = 1 / sqrt(tau)
    @iid b ~ Normal(0.0, sigma) size=length(n)
    eta = alpha0 .+ alpha1 .* x1 .+ alpha2 .* x2 .+ alpha12 .* x1 .* x2 .+ b
    @batch for i in eachindex(n)
        @observe n[i] ~ BinomialLogit(N[i], eta[i])
    end
    return nothing
end

@wren function seeds_centered_model(n, N, x1, x2)
    alpha0 ~ Normal(0.0, 1.0)
    alpha1 ~ Normal(0.0, 1.0)
    alpha2 ~ Normal(0.0, 1.0)
    alpha12 ~ Normal(0.0, 1.0)
    sigma ~ HalfCauchy(0.0, 1.0)
    @iid c ~ Normal(0.0, sigma) size=length(n)
    @track b = c .- mean(c)
    eta = alpha0 .+ alpha1 .* x1 .+ alpha2 .* x2 .+ alpha12 .* x1 .* x2 .+ b
    @batch for i in eachindex(n)
        @observe n[i] ~ BinomialLogit(N[i], eta[i])
    end
    return nothing
end

@wren function seeds_stanified_model(n, N, x1, x2)
    alpha0 ~ Normal(0.0, 1.0)
    alpha1 ~ Normal(0.0, 1.0)
    alpha2 ~ Normal(0.0, 1.0)
    alpha12 ~ Normal(0.0, 1.0)
    sigma ~ HalfCauchy(0.0, 1.0)
    @iid b ~ Normal(0.0, sigma) size=length(n)
    eta = alpha0 .+ alpha1 .* x1 .+ alpha2 .* x2 .+ alpha12 .* x1 .* x2 .+ b
    @batch for i in eachindex(n)
        @observe n[i] ~ BinomialLogit(N[i], eta[i])
    end
    return nothing
end

const seeds = seeds_model(data["n"], data["N"], data["x1"], data["x2"])
const seeds_centered = seeds_centered_model(data["n"], data["N"], data["x1"], data["x2"])
const seeds_stanified = seeds_stanified_model(data["n"], data["N"], data["x1"], data["x2"])

end
