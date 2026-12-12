# PosteriorDB: seeds_data-seeds_model, seeds_data-seeds_centered_model,
# seeds_data-seeds_stanified_model. All three use the same dataset.
module Seeds

using PosteriorDB
using Statistics: mean
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "seeds_data-seeds_model")),
    )
end

@wren function seeds_model(n, N, x1, x2)
    alpha0 ~ WD.Normal(0.0, 1000.0)
    alpha1 ~ WD.Normal(0.0, 1000.0)
    alpha12 ~ WD.Normal(0.0, 1000.0)
    alpha2 ~ WD.Normal(0.0, 1000.0)
    tau ~ WD.Gamma(0.001, 1 / 0.001)
    @track sigma = 1 / sqrt(tau)
    @iid b ~ WD.Normal(0.0, sigma) size=length(n)
    eta = alpha0 .+ alpha1 .* x1 .+ alpha2 .* x2 .+ alpha12 .* x1 .* x2 .+ b
    @batch for i in eachindex(n)
        @observe n[i] ~ WD.BinomialLogit(N[i], eta[i])
    end
    return nothing
end

@wren function seeds_centered_model(n, N, x1, x2)
    alpha0 ~ WD.Normal(0.0, 1.0)
    alpha1 ~ WD.Normal(0.0, 1.0)
    alpha12 ~ WD.Normal(0.0, 1.0)
    alpha2 ~ WD.Normal(0.0, 1.0)
    sigma ~ WD.HalfCauchy(0.0, 1.0)
    @iid c ~ WD.Normal(0.0, sigma) size=length(n)
    @track b = c .- mean(c)
    eta = alpha0 .+ alpha1 .* x1 .+ alpha2 .* x2 .+ alpha12 .* x1 .* x2 .+ b
    @batch for i in eachindex(n)
        @observe n[i] ~ WD.BinomialLogit(N[i], eta[i])
    end
    return nothing
end

@wren function seeds_stanified_model(n, N, x1, x2)
    alpha0 ~ WD.Normal(0.0, 1.0)
    alpha1 ~ WD.Normal(0.0, 1.0)
    alpha12 ~ WD.Normal(0.0, 1.0)
    alpha2 ~ WD.Normal(0.0, 1.0)
    sigma ~ WD.HalfCauchy(0.0, 1.0)
    @iid b ~ WD.Normal(0.0, sigma) size=length(n)
    eta = alpha0 .+ alpha1 .* x1 .+ alpha2 .* x2 .+ alpha12 .* x1 .* x2 .+ b
    @batch for i in eachindex(n)
        @observe n[i] ~ WD.BinomialLogit(N[i], eta[i])
    end
    return nothing
end

const seeds = seeds_model(data["n"], data["N"], data["x1"], data["x2"])
const seeds_centered = seeds_centered_model(data["n"], data["N"], data["x1"], data["x2"])
const seeds_stanified = seeds_stanified_model(data["n"], data["N"], data["x1"], data["x2"])

end
