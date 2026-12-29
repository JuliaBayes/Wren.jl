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
            @test result ≈ gradient atol=1e-12 nans=true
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
