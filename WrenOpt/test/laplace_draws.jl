@testset "Gaussian regression with Laplace slopes" begin
    @wren function slopes(y, X, d)
        @iid shift ~ Laplace(0.0, d) size=size(X, 2)
        a ~ Normal(0.7, 1.3)
        σ ~ HalfNormal(0.0, 0.8)
        μ = a .+ X*shift
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
        return μ
    end
    y = repeat([1.25, 0.65, -0.75, -1.35], 4)
    x = repeat([1.0, 1.0, -1.0, -1.0], 4)
    design(w) = hcat(x, w*repeat([1.0, -1.0, -1.0, 1.0], 4))
    # The mean squared residual is 0.09 + (a+0.05)^2 +
    # (shift[1]-1)^2 + (w*shift[2])^2. Integrate the Normal intercept,
    # then use quadrature for each Laplace slope at fixed σ and for σ.
    for (w, scale, first_slope, second_abs) in
        ((0.7, 0.36260564, 0.97130819, 0.08482140), (0.0, 0.35167983, 0.97307022, 0.3))
        m=slopes(y, design(w), 0.3)
        draws=posterior_draws(Xoshiro(39), m, 5000)
        draw=first(draws)
        @test keys(NamedTuple(draw)) == (:shift, :a, :σ)
        @test return_value(m, draw) ≈ draw[@vn(a)] .+ design(w)*draw[@vn(shift)]
        @test draw ==
              only(posterior_draws(Xoshiro(39), optimize_model(m; aggressive=true), 1))
        @test abs(mean(d->d[@vn(σ)], draws)-scale)<0.007
        @test abs(mean(d->d[@vn(a)], draws)+0.046)<0.008
        @test abs(mean(d->d[@vn(shift)][1], draws)-first_slope)<0.008
        @test abs(mean(d->abs(d[@vn(shift)][2]), draws)-second_abs)<(w==0 ? 0.023 : 0.008)
    end
    @test_throws ArgumentError posterior_draws(Xoshiro(1), slopes(x, design(0.7), 0.3), 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(1), slopes(y, design(0.0), 1e308), 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(1), slopes(y, design(0.0), 0.03), 1)
    @wren function supplied(y, X, prior, noise)
        @iid shift ~ prior size=size(X, 2)
        a ~ Normal(0.7, 1.3)
        σ ~ noise
        μ = a .+ X*shift
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
        return μ
    end
    fixed=slopes(y, design(0.7), 0.3)
    given=supplied(y, design(0.7), Laplace(0.0, 0.3), HalfNormal(0.0, 0.8))
    @test posterior_draws(Xoshiro(39), given, 8) == posterior_draws(Xoshiro(39), fixed, 8)
    @test_throws ArgumentError posterior_draws(
        Xoshiro(1),
        supplied(y, design(0.7), Laplace(1.0, 0.3), HalfNormal(0.0, 0.8)),
        1,
    )

    @wren function cancelling(y, X, b)
        a ~ Normal()
        @iid δ ~ Laplace(0.0, b) size=1
        σ ~ HalfNormal()
        μ = (a .+ X*δ) .- X*δ
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    # A large product hides the intercept before the columns cancel.
    for (data, X, b) in (
        (repeat([0.9, 1.1], 8), ones(16, 1), 1e22),
        (repeat([0.9e-13, 1.1e-13], 8), fill(1e6, 16, 1), 0.3),
        (repeat([2.25e-162, -2.25e-162], 8), zeros(16, 1), 0.3),
    )
        @test_throws ArgumentError posterior_draws(Xoshiro(1), cancelling(data, X, b), 1)
    end

    @wren function large_intercept(y, X, H, C, b)
        a ~ Normal(0.7, 1.3)
        @iid δ ~ Laplace(0.0, b) size=1
        σ ~ HalfNormal(0.0, 0.8)
        μ = ((H .* a .+ X*δ) .- H .* a) .+ C .* a
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    # The integrated intercept can hide a small slope too.
    s=1e-13
    m=large_intercept(s .* y, reshape(x, :, 1), fill(1e6, 16), fill(s, 16), 0.3s)
    @test_throws ArgumentError posterior_draws(Xoshiro(1), m, 1)
end

@testset "Independent Laplace locations" begin
    @wren function constant_scale(y, b)
        m ~ Flat()
        @observe @iid y ~ Laplace(m, b)
    end
    @wren function unknown_scale(y)
        m ~ Flat()
        b ~ InverseGamma(2.0, 1.0)
        @observe @iid y ~ Laplace(m, b)
    end
    @wren function unknown_rate(y)
        r ~ Gamma(2.0, 1.0)
        m ~ Flat()
        for i in eachindex(y)
            @observe y[i] ~ Laplace(m, 1/r)
        end
    end
    # The likelihood is flat between the readings. The two tails together
    # weigh b for fixed scale, or (1+2)/3 after integrating the scale.
    y=[0.0, 2.0]
    for (model, mass, names) in (
        (constant_scale(y, 2.0), 0.5, (:m,)),
        (unknown_scale(y), 2/3, (:m, :b)),
        (unknown_rate(y), 2/3, (:r, :m)),
    )
        xs=posterior_draws(Xoshiro(458), model, 6000)
        @test keys(NamedTuple(first(xs)))==names
        @test abs(mean(x->0<=x[@vn(m)]<=2, xs)-mass)<0.04
    end
    # At coincident readings the marginal rate is Gamma(3, 1).
    xs=posterior_draws(Xoshiro(52), unknown_rate(zeros(2)), 6000)
    @test abs(mean(x->x[@vn(r)], xs)-3)<0.15
    @test abs(mean(x->abs(x[@vn(m)])>0.5, xs)-1/8)<0.03
    @wren function clipped(y)
        m ~ Uniform(1.0, 3.0)
        @observe y ~ Laplace(m, 2.0)
    end
    xs=posterior_draws(Xoshiro(41), clipped(0.0), 6000)
    @test all(x->1<=x[@vn(m)]<=3, xs)
    @test abs(mean(x->x[@vn(m)]<=2, xs)-1/(1+exp(-0.5)))<0.04
    @wren function centered(n)
        m ~ Normal()
        @iid y ~ Laplace(m) size=n
    end
    model=centered(1) | (; y=[0.0])
    xs=posterior_draws(Xoshiro(7), model, 6000)
    @test abs(mean(x->x[@vn(m)], xs))<0.07
    # Completing the square gives a shifted Normal truncated at zero.
    @test abs(mean(x->abs2(x[@vn(m)]), xs)-0.474864724)<0.06
    @wren function one_reading(prior, y)
        m ~ prior
        @observe y ~ Laplace(m, 1.0)
    end
    xs=posterior_draws(Xoshiro(2), one_reading(Laplace(), 2.0), 6000)
    @test abs(mean(x->0<=x[@vn(m)]<=2, xs)-2/3)<0.04
    @wren function bounded(y, lo, hi, b)
        m ~ Uniform(lo, hi)
        @observe @iid y ~ Laplace(m, b)
    end
    wide=bounded(zeros(2), 0.0, 1e308, 1e308)
    @test all(x->x[@vn(m)]<1e308, posterior_draws(Xoshiro(7), wide, 256))
    narrow=bounded([2.0^53], 2^53+1, 2^53+40, 2.0)
    @test_throws ArgumentError posterior_draws(Xoshiro(7), narrow, 1)
    @wren function tail(y, a, c)
        m ~ Flat()
        b ~ InverseGamma(a, c)
        @observe @iid y ~ Laplace(m, b)
    end
    @test_throws ArgumentError posterior_draws(Xoshiro(7), tail(zeros(1), 0.001, 1.0), 1)
    @test_throws ArgumentError posterior_draws(
        Xoshiro(7),
        tail(zeros(2), 64.0, floatmax(Float64)),
        1,
    )
    @wren function extra(y)
        m ~ Flat()
        @observe @iid y ~ Laplace(m, 1.0)
        @addloglikelihood -m^2
    end
    @test_throws ArgumentError posterior_draws(Xoshiro(1), extra(y), 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(1), constant_scale([1e20], 1.0), 1)
end
