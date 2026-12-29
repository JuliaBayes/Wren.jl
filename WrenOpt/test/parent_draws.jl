@testset "Independent draws with varying intercepts and slopes" begin
    @wren function groups(y, g, x, J, ma, mb)
        σ ~ HalfNormal()
        m ~ Normal(ma, 1.2)
        τa ~ HalfNormal(0.0, 0.9)
        k ~ Normal(mb, 0.8)
        τb ~ HalfNormal()
        @iid a ~ Normal(m, τa) size=J
        @iid b ~ Normal(k, τb) size=J
        μ = a[g] .+ x .* b[g]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    @wren function unscaled(y, g, x)
        σ ~ HalfNormal()
        m ~ Normal(0.1, 1.2)
        τa ~ HalfNormal(0.0, 0.9)
        k ~ Normal(-0.2, 0.8)
        τb ~ HalfNormal()
        @iid u ~ Normal() size=6
        @iid v ~ Normal() size=6
        @track a = m .+ τa .* u
        @track b = k .+ τb .* v
        μ = a[g] .+ x .* b[g]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    g=repeat(1:6; inner=4)
    x=repeat([-0.5, -0.5, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], 3)
    y=0.1 .- 0.2 .* x .+ 0.5 .* (sin.(1.3 .* (1:24)) .+ 0.3 .* g .- x)
    model=groups(y, g, x, 6, 0.1, -0.2)
    draws=posterior_draws(Xoshiro(91), model, 1500)
    @test keys(NamedTuple(first(draws)))==(:σ, :m, :τa, :k, :τb, :a, :b)
    # Integrate the coefficients directly in observation space. In
    # particular, the two group covariance terms share the same labels.
    means=0.1 .- 0.2 .* x
    shared=(0.8^2 .* (x*x')) .+ 1.2^2
    G=Float64.(g .== g')
    X=G .* (x*x')
    ranges=((1:25) .- 0.5) .* (π/50)
    grid=[(σ, a, b) for σ in ranges, a in ranges, b in ranges]
    weight=map(grid) do point
        σ, a, b=tan.(point)
        C=σ^2*I + shared + a^2*G + b^2*X
        law=MvNormalScale(means, cholesky(Symmetric(C)).L)
        exp(logdensityof(law, y)-(σ^2+(a/0.9)^2+b^2)/2)*prod(t->1+t^2, (σ, a, b))
    end
    for (i, key) in enumerate((@vn(σ), @vn(τa), @vn(τb)))
        p=map(t->t[i], grid)
        μ=sum(weight .* p)/sum(weight)
        variance=sum(weight .* (p .- μ) .^ 2)/sum(weight)
        @test abs(mean(atan(d[key]) for d in draws)-μ) < 5sqrt(variance/length(draws))
    end
    other=only(posterior_draws(Xoshiro(91), unscaled(y, g, x), 1))
    @test first(draws)[@vn(a)] ≈ other[@vn(m)] .+ other[@vn(τa)] .* other[@vn(u)]
    @test first(draws)[@vn(b)] ≈ other[@vn(k)] .+ other[@vn(τb)] .* other[@vn(v)]
    @test_throws ArgumentError posterior_draws(
        Xoshiro(91),
        groups(y, g, zero(x), 6, 0.1, -0.2),
        1,
    )

    # A weak slope leaves substantial probability in the proposal tail.
    # Its two fitted columns can have very different norms.
    h=repeat(1:4; inner=4)
    weak=repeat([-1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0], 2) ./ 8
    obs=repeat([-1.0, 1.0, 1.0, -1.0], 4) ./ 100
    tail=groups(obs, h, weak, 4, 0.0, 0.0)
    @test all(d->isfinite(logjoint(tail, d)), posterior_draws(Xoshiro(17), tail, 100))
    balanced=groups(obs, h, repeat(weak[1:4], 4), 4, 0.0, 0.0)
    @test all(
        d->isfinite(logjoint(balanced, d)),
        posterior_draws(Xoshiro(17), balanced, 100),
    )

    # The residual projection of an exact fit can be nonzero in Float64.
    exact=repeat([-1.0, 0.0, 1.0, 1.0, 0.0, -1.0], 2)
    improper=groups(exact, repeat(1:4; inner=3), exact, 4, 0.0, 1.0)
    @test_throws ArgumentError posterior_draws(Xoshiro(1), improper, 1)
end
