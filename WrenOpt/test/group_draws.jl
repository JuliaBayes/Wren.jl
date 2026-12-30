@testset "Independent draws with two group scales" begin
    @wren function grouped(y, g, x, weighted)
        σ ~ HalfNormal()
        τ ~ Uniform(0.0, 1.5)
        m ~ Normal()
        b ~ Normal()
        @iid a ~ Normal(m, τ) size=6
        μ = a[g] .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
        if weighted
            @addloglikelihood -τ
        end
        return nothing
    end
    g = [1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 6]
    x = repeat([-1.0, 1.0, -1.0, 0.0, 1.0], 3)
    y = [-0.5, -0.4, -0.7, 0.1, 0.7, 0.5, 1.4, -1.2, -0.8, -1.1, 0.3, 1.1, 0.8, 1.6, 1.1]
    draws = posterior_draws(Xoshiro(25), grouped(y, g, x, false), 1500)
    @test all(d -> 0 < d[@vn(τ)] <= 1.5, draws)

    # Integrate the dense Gaussian directly. About 60% of the mass is
    # beyond τ = 2σ, so the joint check also exercises the upper tail.
    grid = [(σ, τ) for σ in 0.025:0.05:3, τ in 0.025:0.05:1.5]
    mass = map(grid) do (σ, τ)
        C = σ^2*I + τ^2 .* (g .== g') + x*x'
        law = MvNormalScale(zeros(length(y)), cholesky(Symmetric(C .+ 1)).L)
        exp(logdensityof(law, y) - σ^2/2)
    end
    for f in ((σ, τ) -> σ, (σ, τ) -> τ, (σ, τ) -> τ > 2σ)
        values = map(p -> f(p...), grid)
        μ = sum(mass .* values)/sum(mass)
        variance = sum(mass .* (values .- μ) .^ 2)/sum(mass)
        average = mean(f(d[@vn(σ)], d[@vn(τ)]) for d in draws)
        @test abs(average-μ) < 5sqrt(variance/length(draws))
    end

    @wren function standardized(y, g, x)
        σ ~ HalfNormal()
        τ ~ Uniform(0.0, 1.5)
        m ~ Normal()
        b ~ Normal()
        @iid z ~ Normal() size=6
        @track a = m .+ τ .* z
        μ = a[g] .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    raw = only(posterior_draws(Xoshiro(25), standardized(y, g, x), 1))
    @test raw[@vn(m)] .+ raw[@vn(τ)] .* raw[@vn(z)] ≈ first(draws)[@vn(a)]
    @test_throws ArgumentError posterior_draws(Xoshiro(25), grouped(y, g, x, true), 1)
    singular = grouped(y, g, ones(length(y)), false)
    @test_throws ArgumentError posterior_draws(Xoshiro(25), singular, 1)

    @wren function many(y, g, x, n)
        σ ~ HalfNormal()
        τ ~ HalfNormal()
        m ~ Normal()
        b ~ Normal()
        @iid a ~ Normal(m, τ) size=n
        μ = a[g] .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    balanced(scale) = many(
        scale .* repeat([-1.0, 1.0, 1.0, -1.0], 32),
        repeat(1:64; inner=2),
        repeat([-1.0, 1.0], 64),
        64,
    )
    concentrated=balanced(1.0)
    # The upper tail is smaller than one ulp of the total mass.
    cdf = WrenOpt.draw_plan(concentrated).plan.cdf
    @test all(>(0), diff(cdf))

    # Quadruple the residual scale. The full covariance has eigenvalues
    # r=σ² and q=r+2τ² each 63 times, plus r+128 and q+128. The response
    # lies in the first eigenspace with squared norm 2048. Integrating
    # that density against both half-Normal priors gives these means.
    wide=balanced(4.0)
    draws=posterior_draws(Xoshiro(458), wide, 2000)
    @test abs(mean(d->d[@vn(σ)], draws)-3.85412)<0.03
    @test abs(mean(d->d[@vn(τ)], draws)-0.26295)<0.03
end

@testset "A shared intercept and varying slopes" begin
    @wren function varying(y, g, x)
        a ~ Normal(0.3, 1.4)
        σ ~ HalfNormal()
        τ ~ HalfNormal()
        m ~ Normal(-0.2, 0.6)
        @iid b ~ Normal(m, τ) size=4
        μ = a .+ x .* b[g]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    x = [0.0, 0.0, 1.0, 1.0, -0.8, 2.0, -1.0, 0.7, 1.1, 1.4]
    g = [1, 1, 2, 2, 3, 3, 3, 4, 4, 4]
    y = [0.2, -0.4, 1.3, 0.6, -1.2, 0.5, -0.1, 1.5, -0.3, 0.8]
    model = varying(y, g, x)
    small, restore = marginalize(model)
    σ, τ = 0.8, 0.5
    point = VarNamedTuple(; σ, τ)
    # The first group has no information about its slope. The second
    # has a constant nonzero column. Both contribute to the intercept.
    C = σ^2*I + (x*x') .* (0.6^2 .+ τ^2 .* (g .== g'))
    law = MvNormalScale(0.3 .- 0.2 .* x, cholesky(Symmetric(C .+ 1.4^2)).L)
    @test loglikelihood(small, point) ≈ logdensityof(law, y)
    ref = VecModel(small, AutoForwardDiff(); latent_source=FromValues(point))
    for ad in (DEFAULT_AD, REACTANT_AD)
        vm=VecModel(small, ad; latent_source=FromValues(point))
        check_gradient(vm, ref, ref.sample)
    end
    rng=Xoshiro(284)
    draws=[restore(rng, point) for _ in 1:3000]
    # Match the full posterior Gaussian using the uncompressed design.
    A = hcat(fill(1.4, length(y)), 0.6 .* x, τ .* x .* (g .== (1:4)'))
    V = inv(I + A'*A/σ^2)
    center = V*(A'*(y .- law.μ))/σ^2
    values = map(draws) do d
        m = d[@vn(m)]
        [(d[@vn(a)]-0.3)/1.4; (m+0.2)/0.6; (d[@vn(b)] .- m) ./ τ]
    end
    Z = stack(values) .- center
    @test all(abs.(mean(Z; dims=2)) .< 5 .* sqrt.(diag(V)/length(values)))
    @test all(
        abs.(Z*Z'/length(values) .- V) .<
        5 .* sqrt.((V .^ 2 .+ diag(V)*diag(V)')/length(values)),
    )
end
