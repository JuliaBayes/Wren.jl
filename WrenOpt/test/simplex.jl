@testset "Repeated simplex coordinates" begin
    @wren function columns(k, n)
        @iid x ~ Dirichlet(ones(k)) size=n
        @addloglikelihood sum(abs2, x)
        return x
    end
    for k in (5, 8, 19)
        m=columns(k, 4)
        fast=optimize_model(m)
        vm=VecModel(fast, DEFAULT_AD)
        ref=VecModel(m, DEFAULT_AD)
        rng=Xoshiro(k)
        for z in (
            zeros(length(ref.sample)),
            randn(rng, length(ref.sample)),
            repeat([3.0, -1.0, 35.0, 1.0], k-1),
            fill(-80.0, length(ref.sample)),
            repeat([80.0, -80.0, 0.0, 0.1], k-1),
            repeat([900.0, -900.0, 0.0, 0.1], k-1),
        )
            @test isfinite(lp(vm, z))
            @test parameters(vm, z)==parameters(ref, z)
            expected, gradient=lp_and_grad(ref, z)
            actual, result=lp_and_grad(vm, z)
            @test actual ≈ expected
            # At the uniform simplex the derivative vanishes. At ±900
            # the inverse map itself can produce a NaN derivative.
            @test result ≈ gradient atol=1e-12 nans=maximum(abs, z)>=900
        end
    end
end

@testset "Repeated word counts" begin
    @wren function tokens(y, group)
        @iid p ~ Dirichlet(ones(7)) size=3
        @iid q ~ Dirichlet(ones(3)) size=4
        probabilities=p*q
        @batch for i in eachindex(y)
            @observe y[i] ~ Categorical(probabilities[:, group[i]])
        end
    end
    y=[1, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 4, 2, 1, 2, 3, 4, 5]
    groups=[fill(3, 9); fill(2, 5); fill(4, 5)]
    m=tokens(y, groups)
    fast=check_model(m; backends=(DEFAULT_AD, AutoMooncake()))
    for T in (Float32, Float64)
        for tiny in (T(0), T(1e-35), T(0.1))
            p=fill(tiny, 7, 3)
            p[end, :].=1-6tiny
            vals=VarNamedTuple(; p, q=fill(T(1/3), 3, 4))
            @test typeof(loglikelihood(fast, vals))===typeof(loglikelihood(m, vals))
            # Both scores sum in the precision of the supplied probabilities.
            @test loglikelihood(fast, vals) ≈ loglikelihood(m, vals) rtol=4eps(T)
        end
    end
end

@testset "Short and long documents in one mixture" begin
    @wren function mixed_documents(y, group, α)
        @iid θ ~ Dirichlet(α) size=3
        @iid φ ~ Dirichlet(ones(2)) size=2
        probabilities=φ*θ
        @batch for i in eachindex(y)
            @observe y[i] ~ Categorical(probabilities[:, group[i]])
        end
    end
    @wren function distinct(α, y, group)
        @iid θ ~ Dirichlet(α) size=1
        @iid φ ~ Dirichlet(ones(4)) size=4
        p=φ*θ
        @batch for i in eachindex(y)
            @observe y[i] ~ Categorical(p[:, group[i]])
        end
    end
    # Even after row scaling the path with four distinct topics can underflow.
    unsafe=distinct(fill(1e-120, 4), collect(1:4), ones(Int, 4))
    @test_throws ArgumentError marginalize(unsafe, :θ)
    a=1e-20
    four=distinct(fill(a, 4), collect(1:4), ones(Int, 4))
    reduced, restore=marginalize(four, :θ)
    point=VarNamedTuple(; φ=Matrix{Float32}(I, 4, 4))
    expected=3log(a)-log(4)-sum(i->log(4a+i), 1:3)
    @test loglikelihood(reduced, point) ≈ expected
    # Each observed word forces its own topic, leaving a uniform simplex.
    rng=Xoshiro(2)
    @test mean(i -> restore(rng, point)[@vn(θ)][:, 1], 1:500) ≈ fill(0.25, 4) atol=0.05
    α=[2.0, 3.0]
    longer=mixed_documents(ones(Int, 15), [fill(1, 3); fill(2, 6); fill(3, 6)], α)
    @test_throws ArgumentError marginalize(longer)
    y=[1, 2, 1, 1, 2, 1, 2, 1, 2, 1, 1, 1, 2]
    m=mixed_documents(y, [fill(1, 3); fill(2, 6); fill(3, 4)], α)
    reduced, restore=marginalize(m)
    @test_throws ArgumentError marginalize(m, :θ)
    A=[0.6 0.1; 0.4 0.9]
    θ=reshape([0.75, 0.25], :, 1)
    point=VarNamedTuple(; φ=A, θ)
    function evidence(words)
        # Sum over the component of each token before grouping by counts.
        assignments=Iterators.product(ntuple(i -> 1:2, length(words))...)
        return sum(assignments) do allocation
            counts=zeros(Int, 2)
            result=1.0
            for (i, k) in pairs(allocation)
                result*=A[words[i], k]*(α[k]+counts[k])/(sum(α)+i-1)
                counts[k]+=1
            end
            result
        end
    end
    expected=log(evidence(y[1:3]))+sum(log, (A*θ)[y[4:9]])+log(evidence(y[10:13]))
    @test loglikelihood(reduced, point) ≈ expected
    @test restore(Xoshiro(2), point)[@vn(θ)][:, 2] == vec(θ)
    # A valid Float32 column can miss the Float64 support tolerance.
    f32=reshape(Float32[0.1, 0.9], 2, 1)
    draw=restore(Xoshiro(2), VarNamedTuple(; φ=A, θ=f32))
    @test draw[@vn(θ)][:, 2] == vec(f32)
    @test isfinite(logjoint(m, draw))
    # No observation lifts either shape away from zero in the empty column.
    empty_doc=mixed_documents(ones(Int, 12), repeat(1:2; inner=6), [1e-310, 2e-310])
    _, sample=marginalize(empty_doc)
    kept=VarNamedTuple(; φ=A, θ=fill(0.5, 2, 2))
    @test sum(sample(Xoshiro(4), kept)[@vn(θ)][:, 3]) ≈ 1

    # A subnormal probability may still have a finite log derivative.
    singleton, _=marginalize(mixed_documents([1, 2, 2], [1, 2, 3], ones(2)), :θ)
    score(x) = loglikelihood(singleton, VarNamedTuple(; φ=[x 5e-309; 1-x 1.0]))
    @test ForwardDiff.derivative(score, 4e-309) ≈ inv(9e-309)

    ref=VecModel(reduced, AutoForwardDiff(); latent_source=FromValues(point))
    check_gradient(VecModel(reduced, DEFAULT_AD), ref, ref.sample)
    rare=VarNamedTuple(; φ=[1.0e-200 1.0e-200; 1.0 1.0], θ)
    @test loglikelihood(reduced, rare) ≈ count(==(1), y)*log(1.0e-200)
end
