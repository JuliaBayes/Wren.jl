@testset "Independent logit groups with Gaussian effects" begin
    # Conditional on the effects, a flat intercept leaves the log odds
    # in the only informative row flat. Its probability is Beta(2, 4)
    # and the effect scale keeps its half-Cauchy prior.
    @wren function centered_counts(y, N)
        a ~ Flat()
        σ ~ HalfCauchy()
        @iid e ~ Normal(0.0, σ) size=length(y)
        @track centered = e .- mean(e)
        η = a .+ centered
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(N[i], η[i])
        end
    end
    m = centered_counts([2, 0, 0], [6, 0, 0])
    draws = posterior_draws(Xoshiro(45), m, 3500)
    @test keys(NamedTuple(first(draws))) == (:a, :σ, :e)
    ps = map(draws) do d
        e = d[@vn(e)]
        WrenDists.logistic(d[@vn(a)] + first(e) - mean(e))
    end
    @test abs(mean(ps)-1/3) < 5sqrt(2/(63length(draws)))
    @test abs(mean(d -> d[@vn(σ)] > 1, draws)-0.5) < 2.5/sqrt(length(draws))
    @test all(d -> isfinite(logjoint(m, d)), draws)

    # With one informative observation the scale still has its prior
    # law. The cutoffs below are medians, including the half-Normal.
    @wren function scale_prior(y, n, prior)
        a ~ Flat()
        σ ~ prior
        @iid e ~ Normal(0.0, σ) size=length(y)
        η = a .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(n[i], η[i])
        end
    end
    for (prior, cutoff) in (
        (Uniform(0.0, 0.6), 0.3),
        (HalfNormal(), 0.6744897501960817),
        (Exponential(), log(2.0)),
    )
        m = scale_prior([2, 0], [6, 0], prior)
        d = posterior_draws(Xoshiro(4), m, 2000)
        @test abs(mean(v -> v[@vn(σ)] < cutoff, d)-0.5) < 2.5/sqrt(length(d))
        @test abs(mean(v -> WrenDists.logistic(v[@vn(a)]+v[@vn(e)][1]), d)-1/3) <
              5sqrt(2/(63length(d)))
    end
    m = scale_prior([2, 0], [6, 0], HalfNormal(0.5, 1.0))
    @test_throws ArgumentError posterior_draws(Xoshiro(52), m, 1)

    @wren function mixed_trials(y, x, n)
        a ~ Normal()
        b ~ Normal()
        σ ~ HalfCauchy()
        @iid e ~ Normal(0.0, σ) size=length(y)
        @track η = a .+ x .* b .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(n, η[i])
        end
    end
    # Independent quadrature over the two logits, the scale and the
    # six individual Normal integrals gives these posterior moments.
    x = [-1.0, -1.0, -1.0, 2.0, 2.0, 2.0]
    y = [2, 3, 4, 0, 3, 4]
    m = mixed_trials(y, x, 6)
    draws = posterior_draws(Xoshiro(11), m, 5000)
    @test abs(mean(d -> d[@vn(a)], draws)+0.15345) < 5*0.491/sqrt(length(draws))
    @test abs(mean(d -> d[@vn(b)], draws)+0.17954) < 5*0.350/sqrt(length(draws))
    @test abs(mean(d -> d[@vn(σ)] > 1.2, draws)-0.26110) < 2.5/sqrt(length(draws))
    @test all(d -> isfinite(logjoint(m, d)), draws)
    @test_throws ArgumentError posterior_draws(Xoshiro(9), mixed_trials(y, ones(6), 6), 1)
    @test_throws ArgumentError posterior_draws(
        Xoshiro(9),
        mixed_trials(y, collect(1.0:6.0), 6),
        1,
    )
    close = repeat([1.0, 1.0+2.0^-46], 3)
    @test_throws ArgumentError posterior_draws(Xoshiro(9), mixed_trials(y, close, 6), 1)

    # A flat intercept and slope give two independent flat logits, even
    # after shifting by the effects. The probabilities are independent
    # Beta(1,4) and Beta(4,1) draws. Rejecting early must preserve both.
    @wren function two_groups(y, x)
        a ~ Flat()
        b ~ Flat()
        σ ~ Uniform(0.0, 0.6)
        @iid e ~ Normal(0.0, σ) size=length(y)
        η = a .+ x .* b .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(5, η[i])
        end
    end
    draws = posterior_draws(Xoshiro(21), two_groups([1, 4], [0.0, 1.0]), 3000)
    ps = map(draws) do d
        a, b, e = d[@vn(a)], d[@vn(b)], d[@vn(e)]
        WrenDists.logistic.((a+e[1], a+b+e[2]))
    end
    v = 2/75
    @test abs(mean(first, ps)-0.2) < 5sqrt(v/length(ps))
    @test abs(mean(last, ps)-0.8) < 5sqrt(v/length(ps))
    @test abs(mean(p -> (first(p)-0.2)*(last(p)-0.8), ps)) < 5v/sqrt(length(ps))

    @wren function precision_effects(y, N)
        τ ~ Gamma(0.001, 1 / 0.001)
        @track σ = 1 / sqrt(τ)
        @iid e ~ Normal(0.0, σ) size=length(y)
        a ~ Normal()
        η = a .+ e
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(N[i], η[i])
        end
    end
    m = precision_effects([1, 2, 3, 4, 5], fill(6, 5))
    draws = posterior_draws(Xoshiro(18), m, 2000)
    @test keys(NamedTuple(first(draws))) == (:τ, :e, :a)
    @test abs(mean(d -> d[@vn(a)]>0, draws)-0.5) < 2.5/sqrt(length(draws))
    @test all(d -> d[@vn(τ)] > 0 && isfinite(logjoint(m, d)), draws)
    # A single interior observation and a small Gamma shape would
    # give a scale proposal with an unrepresentably heavy tail.
    m = precision_effects([8], [16])
    @test_throws ArgumentError posterior_draws(Xoshiro(8), m, 1)
end
