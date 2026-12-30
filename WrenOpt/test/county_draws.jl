@testset "Independent posterior draws with a shared slope" begin
    @wren function fixed_groups(y, x, g, offset)
        @iid a ~ Normal(1.25, 1.5) size=3
        b ~ Normal(offset, 0.8)
        σ ~ HalfNormal(0.0, 0.75)
        μ = a[g] .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    g = [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    x = [0, 1, 2, 1, 2, 1, 0, 2, 1, 0, 1, 1]
    y = [1.0, 1.4, 1.2, 0.5, 1.0, 1.3, 1.2, 2.1, 1.6, 1.1, 1.3, 1.0]
    draws = posterior_draws(Xoshiro(65), fixed_groups(y, x, g, -1.2), 1500)

    # Integrate the coefficients using the dense observation covariance.
    grid = 0.0125:0.025:4
    mass = map(grid) do σ
        C = σ^2*I + 1.5^2 .* (g .== g') + 0.8^2 .* (x*x')
        law = MvNormalScale(1.25 .- 1.2 .* x, cholesky(Symmetric(C)).L)
        exp(logdensityof(law, y) - (σ/0.75)^2/2)
    end
    μ = sum(grid .* mass)/sum(mass)
    variance = sum((grid .- μ) .^ 2 .* mass)/sum(mass)
    @test abs(mean(d[@vn(σ)] for d in draws)-μ) < 5sqrt(variance/length(draws))
    spread = sum((grid .- μ) .^ 4 .* mass)/sum(mass) - variance^2
    @test abs(mean((d[@vn(σ)]-μ)^2 for d in draws)-variance) < 5sqrt(spread/length(draws))
    @test !Base.mightalias(draws[1][@vn(a)], draws[2][@vn(a)])

    # Conditioning on every intercept leaves a standard Normal pivot.
    z = map(draws) do d
        v = d[@vn(σ)]^2
        precision = inv(0.8^2) + sum(abs2, x)/v
        shift = -1.2/0.8^2 + sum(x .* (y .- d[@vn(a)][g]))/v
        (precision*d[@vn(b)] - shift)/sqrt(precision)
    end
    @test abs(mean(z)) < 5/sqrt(length(z))
    @test abs(mean(abs2, z)-1) < 5sqrt(2/length(z))

    @wren function standardized_groups(y, X, g)
        @iid raw ~ Normal() size=3
        @iid b ~ Normal(-1.2, 0.8) size=size(X, 2)
        σ ~ HalfNormal(0.0, 0.75)
        @track a = 1.25 .+ 1.5 .* raw
        μ = a[g] .+ X*b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    model = standardized_groups(y, hcat(Float64.(x)), g)
    other = only(posterior_draws(Xoshiro(65), model, 1))
    @test 1.25 .+ 1.5 .* other[@vn(raw)] ≈ first(draws)[@vn(a)]
    @test other[@vn(b)] ≈ [first(draws)[@vn(b)]]

    # A column constant within groups is confounded with the intercepts. A slope
    # prior far from the fit exhausts the scale penalty in the envelope.
    singular = fixed_groups(y, g, g, -1.2)
    @test_throws ArgumentError posterior_draws(Xoshiro(65), singular, 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(65), fixed_groups(y, x, g, -4.0), 1)
end
