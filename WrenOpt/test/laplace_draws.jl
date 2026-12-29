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
