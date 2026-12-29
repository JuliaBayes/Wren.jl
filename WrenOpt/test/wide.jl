@testset "Intercept at the mean design row" begin
    @wren function slopes(X, y)
        α ~ Normal(0.1, 2.0)
        d=size(X, 2)
        @iid z ~ Normal() size=d
        τ ~ Exponential()
        @iid λ ~ HalfTDist(3.0, 0.0, 1.0) size=d
        c ~ InverseGamma(2.0, 3.0)
        @track β = let width=2.0*sqrt(c)
            w=sqrt.(width^2 .* λ .^ 2 ./ (width^2 .+ τ^2 .* λ .^ 2))
            z .* w .* τ
        end
        @track f=α .+ X*β
        @batch for i in eachindex(y)
            @observe y[i] ~ BernoulliLogit(f[i])
        end
        @track probability=1.0 ./ (1.0 .+ exp.(-f))
        return f
    end
    X=[2.0 0.1 -0.5; 3.0 -0.1 -1.0]
    m=slopes(X, [0, 1])
    plain=check_model(m; backends=(DEFAULT_AD, AutoMooncake()))
    point=VarNamedTuple(; α=0.25, z=[0.1, -0.2, 0.5], τ=0.75, λ=[0.3, 1.0, 1.5], c=0.25)
    ref=VecModel(m, AutoForwardDiff(); latent_source=FromValues(point))
    fast=optimize_model(plain; aggressive=true)
    vm=VecModel(fast, nothing; latent_source=FromValues(point))
    u=vm.sample
    @test u[1] ≈ mean(return_value(m, point))
    @test u[2:end] == ref.sample[2:end]
    # Reuse the evaluator with a new mean design row.
    other=slopes(X .+ 1, [0, 1])
    shifted=VecModel(
        optimize_model(other; aggressive=true),
        nothing;
        latent_source=FromValues(point),
    )
    @test shifted.sample[1] ≈ mean(return_value(other, point))
    # A model-space callback can consume the same RNG as the source.
    function record_random(model)
        rng=Xoshiro(82)
        observer=WrenCore.VNTAccumulator{:Coin}((args...) -> rand(rng))
        result=last(
            evaluate(
                model,
                FromPrior(rng),
                OriginalSpace(),
                AccumulatorTuple(observer),
                EvalContext{false}(),
            ),
        )
        return result[:Coin].values
    end
    @test record_random(fast)==record_random(m)
    @test parameters(fast, Xoshiro(4)) == parameters(m, Xoshiro(4))
    @test tracked_quantities(fast, Xoshiro(2)) == tracked_quantities(m, Xoshiro(2))
    @test keys(NamedTuple(parameters(vm, u))) == (:α, :z, :τ, :λ, :c)
    @test return_value(vm, u) ≈ return_value(m, point)
    @test typeof(return_value(vm, Float32.(u))) ===
          typeof(return_value(ref, Float32.(ref.sample)))
    src=FromValues(VarNamedTuple(), WrenCore.FromVector(u, vm.vecinfo))
    @test parameters(fast, src)[@vn(α)] ≈ point[@vn(α)]
    mixed=FromValues(VarNamedTuple(; α=0.1), WrenCore.FromVector(u, vm.vecinfo))
    @test parameters(fast, mixed)[@vn(α)] == 0.1
    @test typeof(parameters(vm, Float32.(u))[@vn(α)]) ===
          typeof(parameters(ref, Float32.(ref.sample))[@vn(α)])
    @test lp(vm, u) ≈ lp(ref, ref.sample)
    @test vector_parameters(VecModel(optimize_model(fast), nothing), point) ≈ ref.sample
    @test lp(VecModel(WrenCore._copy_for_thread(fast), nothing), u) ≈ lp(vm, u)
    # Hold the standardized intercept at zero to read off the shift
    # directly from the original response, including the live scales.
    function target(v)
        shift=mean(return_value(ref, [zero(first(v)); v[2:end]]))
        return lp(ref, [v[1]-shift; v[2:end]])
    end
    for ad in (DEFAULT_AD, AutoMooncake(), REACTANT_AD)
        t=VecModel(fast, ad; latent_source=FromValues(point))
        for v in (u, u .+ 0.2)
            score, grad=lp_and_grad(t, v)
            @test score ≈ target(v)
            @test grad ≈ ForwardDiff.gradient(target, v)
        end
    end

    centered=slopes(X .- mean(X; dims=1), [0, 1])
    same=VecModel(
        optimize_model(centered; aggressive=true),
        nothing;
        latent_source=FromValues(point),
    )
    @test same.sample == ref.sample
    # An intercept used in a scale must already be in the original coordinates.
    @wren function coupled(X, y)
        α ~ Normal()
        @iid z ~ Normal() size=size(X, 2)
        @iid w ~ Exponential(exp(α)) size=size(X, 2)
        @track β=z .* w
        @track f=α .+ X*β
        @batch for i in eachindex(y)
            @observe y[i] ~ BernoulliLogit(f[i])
        end
    end
    model=coupled(X, [0, 1])
    q=VarNamedTuple(; α=0.5, z=ones(3), w=ones(3))
    @test vector_parameters(VecModel(optimize_model(model; aggressive=true), nothing), q) ==
          vector_parameters(VecModel(model, nothing), q)
end
