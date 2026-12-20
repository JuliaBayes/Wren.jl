# PosteriorDB: GLMM_Poisson_data-GLMM_Poisson_model
module GLMMPoisson

using PosteriorDB
using WrenCore: @wren
using WrenDists

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(
            PosteriorDB.posterior(pdb, "GLMM_Poisson_data-GLMM_Poisson_model"),
        ),
    )
end

@wren function glmm_poisson_model(counts, year, year_squared, year_cubed, n)
    alpha ~ Uniform(-20.0, 20.0)
    beta1 ~ Uniform(-10.0, 10.0)
    beta2 ~ Uniform(-10.0, 10.0)
    beta3 ~ Uniform(-10.0, 10.0)
    @iid eps ~ Flat() size=n
    sigma ~ Uniform(0.0, 5.0)
    @track log_lambda =
        alpha .+ beta1 .* year .+ beta2 .* year_squared .+ beta3 .* year_cubed .+ eps
    @batch for i in eachindex(counts)
        @observe counts[i] ~ PoissonLog(log_lambda[i])
    end
    @observe @iid eps ~ Normal(0.0, sigma) size=n
    @track lambda = exp.(log_lambda)
    return nothing
end

const model = let
    counts = data["C"]
    year = data["year"]
    glmm_poisson_model(counts, year, year .^ 2, year .^ 3, data["n"])
end

end
