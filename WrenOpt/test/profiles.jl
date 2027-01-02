returned_time(t, speed) = t
saturation(t, speed) = -expm1(-t*speed)

@testset "Grouped Gaussian responses with a shared exposure" begin
    @wren function response(y, group, visit, times, area, f)
        a ~ Normal(0.3, 1.1)
        s ~ LogNormal(-0.2, 0.5)
        @iid peak ~ LogNormal(a, s) size=length(area)
        noise ~ LogNormal(-0.5, 0.4)
        speed ~ LogNormal(0.1, 0.7)
        @track curve = f.(times, speed)
        @track expected = peak[group] .* area[group] .* curve[visit]
        errors = noise .* area[group]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(expected[i], errors[i])
        end
        @track population = exp(a)
        return curve
    end
    # A vector of errors scales each residual before squaring it.
    huge=response([1e160], [1], [1], [1.0], [2.0], returned_time)
    point=VarNamedTuple(a=0.0, s=1.0, peak=[1.0], speed=1.0, noise=5e49)
    @test isfinite(loglikelihood(huge, point))
    @test loglikelihood(optimize_model(huge), point) ≈ loglikelihood(huge, point)
    group=[1, 1, 1, 2, 2, 2, 1, 2]
    visit=[1, 2, 3, 1, 3, 3, 1, 2]
    times=[0.1, 1.0, 2.0]
    areas=[7, 12, 16]
    y=[1, 3, 6, 2, 14, 13, 0, 9]
    model=response(y, group, visit, times, areas, saturation)
    fast=check_model(model; backends=ALL_BACKENDS)
    @test tracked_quantities(fast, Xoshiro(1)) == tracked_quantities(model, Xoshiro(1))
    @test return_value(fast, Xoshiro(2)) == return_value(model, Xoshiro(2))
    @test parameters(fast, Xoshiro(3)) == parameters(model, Xoshiro(3))

    small, restore = marginalize(fast)
    @test_throws ArgumentError marginalize(model, :peak)
    @test_throws ArgumentError marginalize(
        response(y, group, visit, times, [7, 0, 16], saturation),
    )
    @test_throws ArgumentError marginalize(
        response(y, group, visit, times[1:2], areas, saturation),
    )
    check_marginal(small)
    p=VarNamedTuple(; s=0.25, noise=0.3, speed=0.9, peak=[0.7, 1.1, 1.2])
    variance=inv(inv(1.1^2)+3/0.25^2)
    location=variance*(0.3/1.1^2+sum(log, p[@vn(peak)])/0.25^2)
    conditional=Normal(location, sqrt(variance))
    full=restore(Xoshiro(9), p)
    @test keys(NamedTuple(full)) == (:a, :s, :peak, :noise, :speed)
    @test full[@vn(a)] ≈ rand(Xoshiro(9), conditional)
    @test logjoint(small, p) ≈ logjoint(model, full)-logdensityof(conditional, full[@vn(a)])
    vm=VecModel(small, nothing; latent_source=FromValues(p))
    curve=saturation.(times, 0.9)
    shift=[
        log(hypot(0.3*exp(-0.3), sqrt(sum(abs2, curve[visit[group .== j]]; init=0.0)))) for
        j in eachindex(areas)
    ]
    @test vm.sample[(end-2):end] ≈ log.(p[@vn(peak)])+shift
    @test lp(vm, vm.sample) ≈ logjoint(small, p)+log(0.25*0.3*0.9)+sum(log, p[@vn(peak)])
    @test parameters(vm, vm.sample)[@vn(peak)] ≈ p[@vn(peak)]
    balanced=response(
        y[1:6],
        [1, 1, 2, 2, 3, 3],
        [2, 1, 2, 1, 1, 2],
        times,
        areas,
        saturation,
    )
    shared=marginalize(balanced).model
    @test logjoint(shared, p) ≈
          logjoint(balanced, full)-logdensityof(conditional, full[@vn(a)])
    check_marginal(shared)
    # A finite response can have a tiny amplitude and a very large curve.
    for (group, value, observed, noise) in (
        ([1, 2], 1e150, 1e-49, 1e-50),
        ([1, 2], 1e200, 1.0, 0.3),
        ([1, 2, 1], 1e200, 1.0, 0.3),
    )
        y=fill(observed, length(group))
        m=response(y, group, ones(Int, length(y)), [value], ones(2), returned_time)
        peak=fill(1e-200, 2)
        point=VarNamedTuple(; s=0.25, noise, speed=0.9, peak)
        full=VarNamedTuple(; a=0.3, s=0.25, noise, speed=0.9, peak)
        @test loglikelihood(optimize_model(m), full) ≈ loglikelihood(m, full)
        reduced=marginalize(m).model
        vm=VecModel(reduced, nothing; latent_source=FromValues(point))
        @test all(isfinite, vm.sample)
        @test parameters(vm, vm.sample)[@vn(peak)] ≈ peak
        @test isfinite(lp(vm, vm.sample))
    end
    # Equal log amplitudes have exactly zero contrast even at a tiny scale.
    same=fill(0.03, 3)
    v=VarNamedTuple(; s=1e-20, noise=0.3, speed=0.9, peak=same)
    joint=logjoint(small, v)
    rest=restore(Xoshiro(2), v)
    spread=hypot(1e-20, sqrt(3)*1.1)
    expected=logdensityof(Normal(0.3, spread/sqrt(3)), log(0.03))-log(3)/2 +
             2logdensityof(Normal(0.0, 1e-20), 0.0)-3log(0.03)
    @test joint ≈
          expected +
          loglikelihood(model, rest) +
          logdensityof(LogNormal(-0.2, 0.5), 1e-20) +
          logdensityof(LogNormal(-0.5, 0.4), 0.3) +
          logdensityof(LogNormal(0.1, 0.7), 0.9)
end

@testset "Gaussian amplitudes in a nonlinear response" begin
    @wren function kinetic(y, group, visit, times, n, f)
        μ ~ Normal(0.3, 1.1)
        s ~ LogNormal(-0.2, 0.5)
        @iid peak ~ Normal(μ, s) size=n
        noise ~ LogNormal(-0.5, 0.4)
        speed ~ LogNormal(0.1, 0.7)
        response = f.(times, speed)
        levels = peak[group] .* response[visit]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(levels[i], noise)
        end
        return response
    end
    # BatchedNormal squares before scaling when every row shares one noise level.
    huge=kinetic([1e160], [1], [1], [1.0], 1, returned_time)
    point=VarNamedTuple(μ=0.0, s=1.0, peak=[0.0], speed=1.0, noise=1e50)
    @test loglikelihood(optimize_model(huge), point)==loglikelihood(huge, point)==-Inf
    # Each pair contributes one noise contrast. The remaining three
    # averages split into two group contrasts and one overall mean.
    for (x, noise) in ((1e18, 0.1), (7.0, 1e-20), (10.0, 1e-20))
        paired=kinetic(ones(6), [1, 1, 2, 2, 3, 3], ones(Int, 6), [x], 3, returned_time)
        q=VarNamedTuple(; s=0.25, noise, speed=0.9)
        v=hypot(noise, sqrt(2)*x*hypot(0.25, sqrt(3)*1.1))
        expected=3logdensityof(Normal(0.0, noise), 0.0) +
                 2logdensityof(Normal(0.0, hypot(noise, sqrt(2)*x*0.25)), 0.0) +
                 logdensityof(Normal(sqrt(6)*x*0.3, v), sqrt(6))
        @test loglikelihood(marginalize(paired).model, q) ≈ expected
    end
    zeroed=kinetic(zeros(2), [1, 2], [1, 1], [0.0], 2, saturation)
    free=VarNamedTuple(; s=1e154, noise=1e-155, speed=1.0)
    draw=marginalize(zeroed).reconstruct(Xoshiro(1), free)
    @test all(isfinite, draw[@vn(peak)])
    group=[1, 1, 1, 2, 2, 2, 1, 2]
    visit=[1, 2, 3, 1, 3, 3, 1, 2]
    times=[0.1, 1.0, 2.0]
    y=[0.1, 0.4, 0.6, 0.2, 1.4, 1.3, 0.0, 0.9]
    model=kinetic(y, group, visit, times, 3, saturation)
    fast=check_model(model)
    small, restore=marginalize(fast)
    p=VarNamedTuple(; s=0.25, noise=0.3, speed=0.9)
    g=saturation.(times[visit], 0.9)
    X=(group .== (1:3)') .* g
    Σ=0.3^2*I+0.25^2*X*X'+1.1^2*g*g'
    expected=MvNormalScale(0.3 .* g, cholesky(Symmetric(Σ)).L)
    @test loglikelihood(small, p) ≈ logdensityof(expected, y)
    @test_throws ArgumentError marginalize(model, :noise)
    check_marginal(small)
    @test keys(NamedTuple(restore(Xoshiro(1), p))) == (:μ, :s, :peak, :noise, :speed)
    # The third group has no rows. Its deviation keeps the prior variance.
    rng=Xoshiro(45)
    draws=[restore(rng, p) for _ in 1:3000]
    @test abs(mean(d -> (d[@vn(peak)][3]-d[@vn(μ)])^2, draws)-0.25^2)<0.01
    residual=Σ \ (y-0.3g)
    @test abs(mean(d->d[@vn(μ)], draws)-(0.3+1.1^2*sum(g .* residual)))<0.03
    @test mean(d->d[@vn(peak)], draws) ≈ (0.3 .+ (0.25^2*X' .+ 1.1^2*g')*residual) atol=0.04
end

unexpected_response(t, speed) = error("the curve ran during setup")

@testset "Grouped profile inputs and resolutions" begin
    @wren function weighted(y, group, visit, times, area, f)
        μ ~ Normal(0.3, 1.1)
        s ~ LogNormal()
        @iid peak ~ Normal(μ, s) size=length(area)
        noise ~ LogNormal()
        speed ~ LogNormal()
        response = f.(times, speed)
        levels = peak[group] .* area[group] .* response[visit]
        errors = noise .* area[group]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(levels[i], errors[i])
        end
    end
    exposure=[3, 7]
    observed=[3.5]
    profile(times, f) = weighted(observed, [1], [1], times, exposure, f)
    idle=profile([10], unexpected_response)
    @test optimize_model(idle)!==idle
    # Wren copies separate arguments. The callback below instead gets
    # the very same array that later scales each observation.
    @wren function aliased(y, group, visit, area, f)
        μ ~ Normal()
        s ~ LogNormal()
        @iid peak ~ Normal(μ, s) size=length(area)
        noise ~ LogNormal()
        speed ~ LogNormal()
        response = f.(area, speed)
        levels = peak[group] .* area[group] .* response[visit]
        errors = noise .* area[group]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(levels[i], errors[i])
        end
    end
    @test_throws ArgumentError marginalize(
        aliased(observed, [1], [1], exposure, saturation),
    )
    for (time, f) in (([10], returned_time), ([10.0], returned_time))
        m=profile(time, f)
        for names in ((), (:μ, :peak), (:peak, :μ))
            reduced=first(marginalize(m, names...))
            point=VarNamedTuple(; s=0.25, noise=1e-20, speed=0.9)
            # One reading only measures the sum of two Gaussian effects.
            predictive=Normal(30.0*0.3, 30.0*hypot(1.1, 0.25))
            @test loglikelihood(reduced, point) ≈ logdensityof(predictive, only(observed))
        end
    end

    # Repeated visits can occur in any order. The second grid has
    # one different visit despite identical group sizes and dimensions.
    group=repeat(1:6, 3)
    areas=collect(1.0:6)
    y=sin.(1.0:18)
    times=[0.1, 0.5, 2.0]
    visits=[2, 2, 1, 1, 1, 2, 1, 2, 2, 2, 2, 1, 2, 1, 2, 2, 2, 2]
    p=VarNamedTuple(; s=0.25, noise=0.3, speed=0.9)
    for indices in (visits, [3; visits[2:end]])
        model=weighted(y, group, indices, times, areas, saturation)
        small, restore=marginalize(model)
        g=saturation.(times[indices], 0.9) .* areas[group]
        X=(group .== (1:6)') .* g
        Σ=Diagonal(abs2.(0.3 .* areas[group]))+0.25^2*X*X'+1.1^2*g*g'
        expected=MvNormalScale(0.3 .* g, cholesky(Symmetric(Σ)).L)
        @test loglikelihood(small, p) ≈ logdensityof(expected, y)
        @test isfinite(logjoint(model, restore(Xoshiro(12), p)))
        if indices===visits
            check_model(model; backends=(DEFAULT_AD,))
            # A dot product can lose the entire residual near a perfect fit.
            peak=collect(0.1:0.1:0.6)
            almost=weighted(
                peak[group] .* areas[group] .* saturation.(times[indices], 0.9) .+ 1e-8,
                group,
                indices,
                times,
                areas,
                saturation,
            )
            point=VarNamedTuple(; μ=0.1, s=0.25, peak, noise=1e-8, speed=0.9)
            @test loglikelihood(optimize_model(almost), point) ≈
                  loglikelihood(almost, point)
            check_marginal(small)
            residual=Σ \ (y-0.3g)
            rng=Xoshiro(39)
            draws=[restore(rng, p) for _ in 1:1500]
            @test mean(d->d[@vn(peak)], draws) ≈ (0.3 .+ (0.25^2*X' .+ 1.1^2*g')*residual) atol=0.04
        end
    end

    @wren function dependent(y, group, visit, times)
        μ ~ Normal()
        s ~ LogNormal()
        @iid peak ~ Normal(μ, s) size=2
        noise ~ LogNormal()
        response = saturation.(times, μ)
        levels = peak[group] .* response[visit]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(levels[i], noise)
        end
    end
    @test_throws ArgumentError marginalize(dependent(observed, [1], [1], [2.0]))
end
