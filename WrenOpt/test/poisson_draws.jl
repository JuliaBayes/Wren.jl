@testset "Poisson regression with one Gaussian effect per count" begin
    # Conditional on all effects, a flat log intercept makes the sum
    # of the rates Gamma(sum(y), 1). The law does not depend on the
    # effects, so it also holds after integrating them and their scale.
    @wren function poisson_rows(y)
        σ ~ Uniform(0.0, 0.15)
        @iid e ~ Normal(0.0, σ) size=length(y)
        a ~ Flat()
        η = a .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ PoissonLog(η[i])
        end
    end
    y = repeat([1, 4, 0, 3], 4)
    m = poisson_rows(y)
    draws = posterior_draws(Xoshiro(29), m, 2500)
    @test keys(NamedTuple(first(draws))) == (:σ, :e, :a)
    @test all(d -> 0 < d[@vn(σ)] < 0.15 && isfinite(logjoint(m, d)), draws)
    @test first(draws) == only(posterior_draws(Xoshiro(29), m, 1))
    totals = [sum(exp.(d[@vn(a)] .+ d[@vn(e)])) for d in draws]
    k = sum(y)
    @test abs(mean(totals)-k) < 5sqrt(k/length(draws))
    @test abs(mean(abs2, totals .- k)-k) < 5sqrt((2k^2+6k)/length(draws))

    # A common offset can be absorbed into the flat intercept.
    # Its posterior must be its original Normal law.
    @wren function common_offset(y, x, width)
        a ~ Flat()
        b ~ Normal(1.0, width)
        σ ~ Uniform(0.0, 0.15)
        @iid e ~ Normal(0.0, σ) size=length(y)
        η = a .+ x .* b .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ PoissonLog(η[i])
        end
    end
    offsets = posterior_draws(Xoshiro(42), common_offset(y, ones(length(y)), 0.6), 2500)
    b = [d[@vn(b)] for d in offsets]
    @test abs(mean(b)-1) < 5*0.6/sqrt(length(b))
    @test abs(mean(abs2, b .- 1)-0.36) < 5*0.36*sqrt(2/length(b))
    tiny = common_offset(y, ones(length(y)), 1e-18)
    @test_throws ArgumentError posterior_draws(Xoshiro(42), tiny, 1)

    # For four equal counts the large-scale proposal starts at σ = 1.
    @wren function broad_effects(y)
        σ ~ HalfNormal(0.0, 5.0)
        a ~ Flat()
        @iid e ~ Normal(0.0, σ) size=length(y)
        @batch for i in eachindex(y)
            @observe y[i] ~ PoissonLog(a + e[i])
        end
    end
    draws = posterior_draws(Xoshiro(25), broad_effects(fill(4, 4)), 2500)
    tail = [sum(exp.(d[@vn(a)] .+ d[@vn(e)])) for d in draws if d[@vn(σ)] > 1]
    @test !isempty(tail)
    @test abs(mean(tail)-16) < 5sqrt(16/length(tail))

    @wren function inconsistent_counts(y)
        a ~ Normal(0.0, 1e-11)
        σ ~ Uniform(0.0, 1e-15)
        @iid e ~ Normal(0.0, σ) size=length(y)
        η = a .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ PoissonLog(η[i])
        end
    end
    poor = inconsistent_counts(fill(1_000_000, 40))
    @test_throws ArgumentError posterior_draws(Xoshiro(21), poor, 1)

    # Each group has its own flat log intercept. The shared scale
    # induces no correlation between the two Gamma totals.
    @wren function separate_rates(y, X, extra)
        @iid b ~ Flat() size=size(X, 2)
        @iid e ~ Flat() size=length(y)
        σ ~ HalfNormal(0.0, 0.3)
        @track η = X*b .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ PoissonLog(η[i])
        end
        @observe @iid e ~ Normal(0.0, σ) size=length(y)
        if extra
            @observe @iid e ~ Normal(0.0, 1.0) size=length(y)
        end
    end
    X = repeat([1.0 0.0; 0.0 1.0], 8)
    y = repeat([4, 7, 6, 9], 4)
    m = separate_rates(y, X, false)
    draws = posterior_draws(Xoshiro(45), m, 3000)
    @test keys(NamedTuple(first(draws))) == (:b, :e, :σ)
    @test all(d -> isfinite(logjoint(m, d)), draws)
    totals = stack(d -> X'*exp.(X*d[@vn(b)] .+ d[@vn(e)]), draws)
    k = X'*y
    @test all(abs.(vec(mean(totals; dims=2))-k) .< 5sqrt.(k ./ length(draws)))
    @test abs(mean((totals[1, :] .- k[1]) .* (totals[2, :] .- k[2]))) <
          5sqrt(prod(k)/length(draws))
    @test_throws ArgumentError posterior_draws(Xoshiro(3), separate_rates(y, X, true), 1)
    @test_throws ArgumentError posterior_draws(
        Xoshiro(3),
        separate_rates(y, ones(16, 2), false),
        1,
    )
    @test_throws ArgumentError posterior_draws(Xoshiro(3), poisson_rows(zeros(Int, 16)), 1)
end
