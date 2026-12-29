@testset "Independent draws from balanced Gaussian contrasts" begin
    @wren function slopes(y, g, x, a0, sa, b0, sb)
        ma ~ Normal(a0, sa)
        mb ~ Normal(b0, sb)
        σ ~ PositiveFlat()
        τa ~ PositiveFlat()
        τb ~ PositiveFlat()
        @iid a ~ Normal(ma, τa) size=4
        @iid b ~ Normal(mb, τb) size=4
        μ = a[g] .+ b[g] .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    @wren function crossed(y, g, h, sa, sb)
        ma ~ Normal(0.2, sa)
        mb ~ Normal(-0.4, sb)
        σ ~ Uniform(0.0, 2.0)
        τa ~ Uniform(0.0, 2.0)
        τb ~ Uniform(0.0, 2.0)
        @iid a ~ Normal(2*ma, τa) size=4
        @iid b ~ Normal(0.5*mb, τb) size=4
        μ = a[g] .+ b[h]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    g, h = repeat(1:4; inner=4), repeat(1:4, 4)
    x = repeat([-1.0, -1.0, 1.0, 1.0], 4)
    a, b = [-0.7, -0.3, 0.3, 0.7], [-0.45, -0.2, 0.2, 0.45]
    e = [-1.0, 1.0, -1.0, 1.0]
    y = a[g] .+ 0.4 .* e[g] .* e[h]
    scaled(L) = slopes(L .* (y .+ b[g] .* x), g, x, 0.2L, 2L, -0.4L, 1.5L)
    lines = scaled(1.0)
    grid = crossed(y .+ b[h], g, h, 0.3, 0.4)
    for (model, limit) in ((lines, Inf), (grid, 2.0))
        draws = posterior_draws(Xoshiro(43), model, 1500)
        @test keys(NamedTuple(first(draws))) == (:ma, :mb, :σ, :τa, :τb, :a, :b)
        small = marginalize(model).model
        # Integrate the reduced density in angle coordinates so that the
        # unbounded scales and the region near zero are both covered.
        angles = ((1:24) .- 0.5) .* (atan(limit)/24)
        points = [(s, a, b) for s in angles, a in angles, b in angles]
        mass = map(points) do p
            σ, τa, τb = tan.(p)
            exp(logjoint(small, VarNamedTuple(; σ, τa, τb))) * prod(t -> 1+t^2, (σ, τa, τb))
        end
        for (i, name) in enumerate((@vn(σ), @vn(τa), @vn(τb)))
            values = map(p -> p[i], points)
            μ = sum(mass .* values)/sum(mass)
            variance = sum(mass .* (values .- μ) .^ 2)/sum(mass)
            @test all(d -> 0 < d[name] <= limit, draws)
            @test abs(mean(atan(d[name]) for d in draws)-μ) < 5sqrt(variance/length(draws))
        end
    end
    uneven = crossed(y .+ b[h], g, [2; h[2:end]], 0.3, 0.4)
    @test_throws ArgumentError posterior_draws(Xoshiro(43), uneven, 1)
    diffuse = crossed(y .+ b[h], g, h, 1e17, 1e17)
    @test_throws ArgumentError posterior_draws(Xoshiro(43), diffuse, 1)

    # Flat scale priors make a change of response units exact.
    L = 7.5e152
    small = posterior_draws(Xoshiro(71), lines, 20)
    large = posterior_draws(Xoshiro(71), scaled(L), 20)
    for name in (@vn(σ), @vn(τa), @vn(τb))
        @test [d[name] for d in small] ≈ [d[name]/L for d in large]
    end

    @wren function three(y, g, h, m, s, multiplier)
        ma ~ Normal(m, s)
        mb ~ Normal()
        σ ~ Uniform(0.0, 2.0)
        τa ~ Uniform(0.0, 2.0)
        τb ~ Uniform(0.0, 2.0)
        @iid a ~ Normal(multiplier*ma, τa) size=3
        @iid b ~ Normal(mb, τb) size=3
        μ = a[g] .+ b[h]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    g, h = repeat(1:3; inner=3), repeat(1:3, 3)
    e = [-1.0, 0.0, 1.0]
    y = 0.5 .* e[g] .+ 0.45 .* e[h] .+ 0.1 .* e[g] .* e[h]
    # Three groups yield shape 1/2. A broad parent must leave the
    # conditional variation in the grand mean intact.
    broad = three(y, g, h, 1e17, 1e17, 1)
    draws = posterior_draws(Xoshiro(60), broad, 500)
    z = map(draws) do d
        mean(d[@vn(a)])/sqrt(1 + d[@vn(τb)]^2/3 + d[@vn(σ)]^2/9)
    end
    @test abs(mean(abs2, z)-1) < 5sqrt(2/length(z))
    k = 2^32
    point = VarNamedTuple(σ=0.1, τa=0.5, τb=0.5)
    score(s) = logjoint(marginalize(three(y, g, h, 0, s, k)).model, point)
    @test score(k) ≈ score(float(k))
end
