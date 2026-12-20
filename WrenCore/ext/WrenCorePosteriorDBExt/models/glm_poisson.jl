# PosteriorDB: GLM_Poisson_Data-GLM_Poisson_model
module GLMPoisson

using PosteriorDB
using WrenCore: @wren
using WrenDists

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(
            PosteriorDB.posterior(pdb, "GLM_Poisson_Data-GLM_Poisson_model"),
        ),
    )
end

@wren function glm_poisson_model(counts, year, year_squared, year_cubed)
    alpha ~ Uniform(-20.0, 20.0)
    beta1 ~ Uniform(-10.0, 10.0)
    beta2 ~ Uniform(-10.0, 10.0)
    beta3 ~ Uniform(-10.0, 10.0)
    @track log_lambda =
        alpha .+ beta1 .* year .+ beta2 .* year_squared .+ beta3 .* year_cubed
    @batch for i in eachindex(counts)
        @observe counts[i] ~ PoissonLog(log_lambda[i])
    end
    @track lambda = exp.(log_lambda)
    return nothing
end

const model = let
    counts = data["C"]
    year = data["year"]
    glm_poisson_model(counts, year, year .^ 2, year .^ 3)
end

end
