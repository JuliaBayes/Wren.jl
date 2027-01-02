@testset "Shared scale in a Normal recurrence" begin
    @wren function predictions(y)
        a ~ Normal()
        b ~ Normal()
        σ ~ Exponential()
        x = zeros(typeof(a), length(y))
        x[1] = a
        for i in 2:length(y)
            x[i] = a + b * (y[i-1] - x[i-1])
        end
        @batch for t in eachindex(y)
            @observe y[t] ~ Normal(x[t], σ)
        end
    end
    m = predictions(sin.(1:10))
    fast = check_model(m)
    narrow = VarNamedTuple(a=0.2f0, b=-0.3f0, σ=0.7f0)
    @test loglikelihood(fast, narrow) == loglikelihood(m, narrow)
    sites(model) = recorded(model, LogLikelihoodAccumulator(), Sites(Any[]))[:Sites].entries
    @test sites(fast) == sites(m)

    # The shared-scale batch squares before dividing. Standardizing each
    # residual first would give a finite score for this input.
    large = predictions([0.0, 1e160])
    p = VarNamedTuple(a=0.0, b=0.0, σ=1e120)
    @test loglikelihood(optimize_model(large), p) == loglikelihood(large, p) == -Inf
end
