@testset "Independent ARMA draws on both sides of the unit circle" begin
    @wren function batched(y, level, noise)
        σ ~ HalfCauchy(0.0, noise)
        ϕ ~ Normal(0.0, 2.0)
        θ ~ Normal(0.0, 2.0)
        μ ~ Normal(0.0, level)
        x = zeros(typeof(μ), length(y))
        x[1] = μ + ϕ*μ
        for t in 2:length(y)
            x[t] = μ + ϕ*y[t-1] + θ*(y[t-1]-x[t-1])
        end
        @batch for t in eachindex(y)
            @observe y[t] ~ Normal(x[t], σ)
        end
    end
    @wren function intercept(y, level, noise, ar, ma)
        μ ~ Normal(0.0, level)
        ϕ ~ Normal(0.0, ar)
        θ ~ Normal(0.0, ma)
        σ ~ HalfCauchy(0.0, noise)
        f = zeros(length(y))
        f[1] = μ
        for j in 2:length(y)
            f[j] = μ + ϕ*y[j-1] + θ*(y[j-1]-f[j-1])
        end
        for i in eachindex(y)
            @observe y[i] ~ Normal(f[i], σ)
        end
    end

    # Integrate the intercept as a univariate Normal, then apply
    # quadrature to the remaining parameters. The reflected part of
    # the likelihood contributes about half the posterior on these data.
    y = [0.25, -1.0, 0.3, 1.0, -0.15, 0.2]
    feedback(y) = batched(y, 10.0, 2.5)
    linear(y) = intercept(y, 10.0, 2.5, 2.0, 2.0)
    for (m, order, mass, center) in (
        (feedback(y), (:σ, :ϕ, :θ, :μ), 0.498928, -0.266387),
        (linear(y), (:μ, :ϕ, :θ, :σ), 0.540209, 0.152507),
    )
        d = posterior_draws(Xoshiro(65), m, 5000)
        @test keys(NamedTuple(first(d))) == order
        @test abs(mean(v -> abs(v[@vn(θ)]) > 1, d)-mass) < 2.5/sqrt(length(d))
        θs = [v[@vn(θ)] for v in d]
        @test abs(mean(θs)-center) < 5sqrt(mean(abs2, θs .- center)/length(d))
        @test all(v -> isfinite(logjoint(m, v)), d)
        @test d[1:3] == posterior_draws(Xoshiro(65), optimize_model(m), 3)
    end
    @test_throws ArgumentError posterior_draws(Xoshiro(2), feedback(ones(50)), 1)
    # A change in the first reading makes a narrow, unstable component
    # appreciable. Replaying a rounded original draw can lose the score.
    z = [cos(i/20)+0.1sin(i^2) for i in 1:160]
    for model in (feedback, linear)
        @test length(posterior_draws(Xoshiro(2), model(z), 4)) == 4
        @test_throws ArgumentError posterior_draws(Xoshiro(2), model([0.1; z[2:end]]), 4)
    end
    function rescaled(w)
        d = posterior_draws(Xoshiro(62), intercept(y .* w, 10w, 2.5w, 2.0, 2.0), 100)
        return [(p[@vn(μ)]/w, p[@vn(ϕ)], p[@vn(θ)], p[@vn(σ)]/w) for p in d]
    end
    @test rescaled(2.0^511) == rescaled(1.0) == rescaled(2.0^-511)
    huge = batched(y .* 1.3e154, 1e156, 1e156)
    @test_throws ArgumentError posterior_draws(Xoshiro(2), huge, 1)
    weak = intercept([1e-25, -1e-25, 0.0, 0.0, 0.0, 1.0], 10.0, 2.5, 1.0f20, 0.02)
    @test_throws ArgumentError posterior_draws(Xoshiro(2), weak, 1)

    @wren function unrelated(y, d)
        μ ~ Normal()
        x = zeros(length(y))
        x[1] = μ
        for i in 2:length(y)
            x[i] = x[i-1] + x[i-1]
        end
        for i in eachindex(y)
            @observe y[i] ~ d
        end
    end
    m = unrelated(y, Normal())
    @test_throws ArgumentError posterior_draws(Xoshiro(2), m, 1)
    @test logjoint(optimize_model(m), VarNamedTuple(μ=0.1)) ≈
          logjoint(m, VarNamedTuple(μ=0.1))
end
