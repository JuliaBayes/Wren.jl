@testset "Repeated count widths" begin
    @wren function dispersed(y, x)
        b ~ Normal()
        σ ~ Exponential()
        r ~ Exponential()
        @iid e ~ Normal(0.0, σ) size=length(y)
        η = b .* x .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ NegativeBinomial(r, r / (r + exp(η[i])))
        end
        return nothing
    end
    @wren function centered(y, x)
        b ~ Normal()
        σ ~ Exponential()
        @iid e ~ Normal(0.0, σ) size=length(y)
        @track c = e .- mean(e)
        η = b .* x .+ c
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(7, η[i])
        end
        return nothing
    end

    # Complementary binomial counts share a width but use opposite anchors.
    y = repeat([0, 7, 1, 6, 3, 4, 2, 5], 8)
    x = sin.(eachindex(y))
    for model in (dispersed(y, x), centered(y, x))
        fast = optimize_model(model; aggressive=true)
        @test fused_counts(fast)
        vm = VecModel(fast, DEFAULT_AD; latent_source=FromPrior(Xoshiro(42)))
        # Dual inputs evaluate the full effect transformation and Jacobian.
        ref = VecModel(fast, AutoForwardDiff(); latent_source=FromPrior(Xoshiro(42)))
        z = collect(range(-0.4, 0.4; length=length(vm.sample)))
        check_gradient(vm, ref, z)
        check_gradient(vm, ref, z .+ 0.3)
    end
end
