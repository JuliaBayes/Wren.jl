@testset "Outputs of a mixed regression" begin
    @wren function report(y, X)
        a ~ Normal(0.7, 1.3)
        @iid shift ~ Laplace(0.0, 0.3) size=size(X, 2)
        σ ~ HalfNormal(0.0, 0.8)
        μ = a .+ X*shift
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
        @track first_value = μ[1]
        return μ
    end
    X = reshape(sin.(1:12), :, 1)
    y = cos.(1:12)
    model = report(y, X)
    small, restore = marginalize(model)
    p = VarNamedTuple(; shift=[0.6], σ=0.5)
    z = y-X*p[@vn(shift)]
    law = MvNormalScale(fill(0.7, 12), cholesky(Symmetric(0.25I+fill(1.3^2, 12, 12))).L)
    @test loglikelihood(small, p) ≈ logdensityof(law, z)
    full = restore(Xoshiro(2), p)
    @test return_value(model, full) ≈ full[@vn(a)] .+ X*full[@vn(shift)]
    @test tracked_quantities(model, full)[@vn(first_value)] ==
          first(return_value(model, full))

    @wren function reused(y, X)
        a ~ Normal(0.7, 1.3)
        @iid shift ~ Laplace(0.0, 0.3) size=size(X, 2)
        σ ~ HalfNormal(0.0, 0.8)
        μ = a .+ X*shift
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
        @addloglikelihood -abs(μ[1])
        return μ
    end
    @test_throws ArgumentError marginalize(reused(y, X), :a)
    @test_throws ArgumentError posterior_draws(Xoshiro(13), reused(y, X), 1)
end
