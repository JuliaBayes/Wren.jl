@testset "Standard Normal sampler scores" begin
    @wren function innovations(dims)
        @iid e ~ Normal(0, 1) size=dims
        return e
    end
    for dims in (67, (8, 9))
        m = innovations(dims)
        opt = check_model(m; backends=ALL_BACKENDS)
        @test parameters(opt, Xoshiro(2)) == parameters(m, Xoshiro(2))
        @test return_value(opt, Xoshiro(3)) == return_value(m, Xoshiro(3))
        original, reduced = VecModel(m, nothing), VecModel(opt, nothing)
        for value in (0.0, 1e200, Inf, NaN)
            x = fill(value, prod(dims))
            @test isequal(lp(original, x), lp(reduced, x))
        end
    end
    @wren function effects(n)
        μ ~ Normal()
        σ ~ Exponential()
        @iid e ~ Normal(μ, σ) size=n
    end
    m = effects(67)
    # The law is standard Normal at this point, but depends on both
    # sampled parameters. Its score must still differentiate through them.
    point = VarNamedTuple(μ=0.0, σ=1.0, e=fill(0.5, 67))
    ref = VecModel(m, AutoForwardDiff(); latent_source=FromValues(point))
    vm = VecModel(optimize_model(m), DEFAULT_AD; latent_source=FromValues(point))
    check_gradient(vm, ref, ref.sample)
end

@testset "Shared Student and Cauchy scores" begin
    @wren function readings(y)
        ν ~ LogNormal()
        m ~ Normal()
        s ~ LogNormal()
        @observe @iid y ~ TDist(ν, m, s)
    end
    @wren function positive(y)
        s ~ LogNormal()
        @batch for i in eachindex(y)
            @observe y[i] ~ HalfCauchy(0.0, s)
        end
    end
    @wren function errors(n)
        m ~ Normal()
        s ~ LogNormal()
        @iid y ~ Cauchy(m, s) size=n
        return y
    end
    @wren function local_scales(n)
        @iid w ~ HalfTDist(1, 0.0, 1.0) size=n
        return w
    end
    y=collect(range(0.1, 2.0; length=67))
    m=readings(y)
    fast=check_model(m; backends=ALL_BACKENDS)
    check_model(positive(y))
    prior=errors(length(y))
    check_model(prior; backends=(DEFAULT_AD, AutoMooncake()))
    latent=local_scales(length(y))
    opt=check_model(latent; backends=(DEFAULT_AD,))
    @test parameters(opt, Xoshiro(2))==parameters(latent, Xoshiro(2))
    @test return_value(opt, Xoshiro(1))==return_value(latent, Xoshiro(1))
    fit=optimize_model(prior | (; y))
    other=fit | (; y=y .+ 4.0)
    point=VarNamedTuple(; m=0.25, s=1.5)
    @test logjoint(other, point) ≈ logjoint(prior | (; y=y .+ 4.0), point)
    @test logjoint(WrenCore._copy_for_thread(fit), point) ≈ logjoint(prior | (; y), point)
    # A finite Student tail can survive even when squaring a residual overflows.
    for values in (y .* 1e205, y .* 1e-8)
        model=readings(values)
        p=VarNamedTuple(; ν=3.0, m=0.0, s=1.0)
        @test isfinite(loglikelihood(model, p))
        @test loglikelihood(optimize_model(model), p) ≈ loglikelihood(model, p)
    end
    @test loglikelihood(optimize_model(positive(-y)), VarNamedTuple(; s=1.0)) == -Inf
    # A product of terms rounded to one loses the entire near-center score.
    centered=prior | (; y=y .* 1e-10)
    zeropeak=VarNamedTuple(; m=0.0, s=1/π)
    @test loglikelihood(optimize_model(centered), zeropeak) ≈
          loglikelihood(centered, zeropeak)
    # Large finite inputs still use the original scale and support checks.
    for p in
        (VarNamedTuple(; ν=2.0, m=0.1, s=1e-130), VarNamedTuple(; ν=2.0, m=1e160, s=1.0))
        @test loglikelihood(fast, p) ≈ loglikelihood(m, p)
    end
    # A subnormal degree of freedom can halve to zero. The iid and
    # scalar densities handle that boundary differently.
    p=VarNamedTuple(; ν=nextfloat(0.0), m=0.0, s=1.0)
    @test isequal(loglikelihood(fast, p), loglikelihood(m, p))
    repeated=readings(fill(1.0, 2))
    @test isequal(loglikelihood(optimize_model(repeated), p), loglikelihood(repeated, p))
    # The iid law promotes the location before subtracting each reading.
    integers=readings(fill(2^24+1, 2))
    p=VarNamedTuple(; ν=4.0, m=Float32(2^24), s=1.0)
    @test loglikelihood(optimize_model(integers), p) ≈ loglikelihood(integers, p)
    @wren function paired(y, s)
        μ ~ Normal()
        @observe @iid y ~ Cauchy(μ, s)
    end
    s=0x1p-60
    for data in
        ([s*j*t for j in 1:16 for t in (1, -1)], s .* repeat([2.0, 3.0, -2.0, -3.0], 8))
        opposite=paired(data, s)
        ref=VecModel(opposite, DEFAULT_AD)
        shifted=VecModel(optimize_model(opposite), DEFAULT_AD)
        @test last(lp_and_grad(shifted, [0.0]))==last(lp_and_grad(ref, [0.0]))
    end
end
