@testset "Independent logit and log-rate regressions" begin
    # In the two groups the flat measures are d(logit p) and d(logit q).
    # Returning to probability gives independent Beta(successes, failures).
    @wren function votes(y, X)
        a ~ Flat()
        @iid b ~ Flat() size=size(X, 2)
        η = a .+ X*b
        @batch for i in eachindex(y)
            @observe y[i] ~ BernoulliLogit(η[i])
        end
    end
    X = reshape([zeros(80); ones(80)], :, 1)
    y = repeat([1, 0, 0, 0], 20)
    model = votes([y; 1 .- y], X)
    draws = posterior_draws(Xoshiro(29), model, 2500)
    p = [WrenDists.logistic(d[@vn(a)]) for d in draws]
    q = [WrenDists.logistic(d[@vn(a)]+only(d[@vn(b)])) for d in draws]
    variance = 0.25*0.75/81
    @test abs(mean(p)-0.25) < 5sqrt(variance/length(p))
    @test abs(mean(q)-0.75) < 5sqrt(variance/length(q))
    @test abs(mean((p .- 0.25) .* (q .- 0.75))) < 5variance/sqrt(length(p))
    @test_throws ArgumentError posterior_draws(Xoshiro(29), votes(ones(Int, 160), X), 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(29), votes([y; y], hcat(X, X)), 1)

    @wren function levels(y, X)
        @iid b~Flat() size=size(X, 2)
        η=X*b
        @batch for i in eachindex(y)
            @observe y[i]~BernoulliLogit(η[i])
        end
    end
    # Each row of G has two successes and two failures. Changing
    # coordinates to G*b gives eight independent Beta(2,2) probabilities.
    G=Matrix{Float64}(I, 8, 8) .+ 0.125
    design=repeat(G, 4, 1)
    observed=[zeros(Int, 16); ones(Int, 16)]
    draws=posterior_draws(Xoshiro(29), levels(observed, design), 3000)
    z=stack(d->WrenDists.logistic.(G*d[@vn(b)]) .- 0.5, draws)
    @test maximum(abs, mean(z; dims=2)) < 5sqrt(0.05/length(draws))
    @test maximum(abs, z*z'/length(draws)-0.05I) < 0.006

    @wren function events(y, X)
        @iid b~Flat() size=size(X, 2)
        η=X*b
        @batch for j in eachindex(y)
            @observe y[j]~PoissonLog(η[j])
        end
    end
    # In log-rate coordinates the same rows give Gamma(2, rate=4).
    draws=posterior_draws(Xoshiro(29), events(observed, design), 3000)
    z=stack(d->exp.(G*d[@vn(b)]) .- 0.5, draws)
    @test maximum(abs, mean(z; dims=2)) < 5sqrt(0.125/length(draws))
    @test maximum(abs, z*z'/length(draws)-0.125I) < 0.035
    empty_cell=copy(observed)
    empty_cell[1:8:end].=0
    @test_throws ArgumentError posterior_draws(Xoshiro(29), events(empty_cell, design), 1)

    # Two distinct predictors x and 2x per coordinate of G*b prevent
    # a saturated fit. Their one-dimensional posteriors still factor.
    predictors=repeat([G; 2G], 4, 1)
    responses=repeat(observed, 2)
    grid=-16.0:0.005:16.0
    for (model, link, weight) in (
        (
            levels(responses, predictors),
            WrenDists.logistic,
            @. inv(cosh(grid/2)*cosh(grid))^4
        ),
        (events(responses, predictors), exp, @. exp(6grid-4*(exp(grid)+exp(2grid)))),
    )
        μ=sum(weight .* link.(grid))/sum(weight)
        variance=sum(weight .* (link.(grid) .- μ) .^ 2)/sum(weight)
        sample=posterior_draws(Xoshiro(29), model, 3000)
        @test sample[1][@vn(b)] !== sample[2][@vn(b)]
        z=stack(d->link.(G*d[@vn(b)]) .- μ, sample)
        @test maximum(abs, mean(z; dims=2)) < 5sqrt(variance/length(sample))
        @test maximum(abs, z*z'/length(sample)-variance*I) < 0.15variance
    end

    @wren function scalar_sum(y)
        @iid b ~ Normal() size=2
        η = b[1] .+ b[2]
        @batch for i in eachindex(y)
            @observe y[i] ~ BernoulliLogit(η[i])
        end
    end
    @test_throws ArgumentError posterior_draws(Xoshiro(29), scalar_sum(y), 1)

    @wren function counts(y, penalty)
        δ ~ Uniform(-1.0, 0.12)
        @observe @iid y ~ PoissonLog(δ)
        if penalty
            @addloglikelihood -δ^2
        end
    end
    @wren function trials(y, n)
        b ~ Normal(-0.2, 0.7)
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(n[i], b)
        end
    end
    data = repeat([2, 0, 1], 16)
    @wren function too_wide(y)
        δ ~ Uniform(-1e308, 1e308)
        @observe @iid y ~ PoissonLog(δ)
    end
    @wren function too_narrow(y)
        δ ~ Normal(1.0, 1e-18)
        @observe @iid y ~ PoissonLog(δ)
    end
    @test_throws ArgumentError posterior_draws(Xoshiro(4), too_narrow(data), 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(4), too_wide(data), 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(4), counts(data, true), 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(4), trials(data, ones(Int, 48)), 1)
    for (m, name, grid) in (
        (counts(data, false), :δ, -0.9995:0.001:0.1195),
        (trials(data, repeat([2, 3, 4], 16)), :b, -4.0:0.001:3.0),
    )
        law = map(x->logjoint(m, VarNamedTuple(; name=>x)), grid)
        weight = exp.(law .- maximum(law))
        μ = sum(weight .* grid)/sum(weight)
        variance = sum(weight .* (grid .- μ) .^ 2)/sum(weight)
        sample = posterior_draws(Xoshiro(21), m, 1500)
        xs = [d[WrenCore.VarName{name}()] for d in sample]
        @test all(d->isfinite(logjoint(m, d)), sample)
        @test abs(mean(xs)-μ) < 5sqrt(variance/length(xs))
    end
end
