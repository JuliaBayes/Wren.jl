module WrenOptDistributionsTests

using Test
using Random: Xoshiro
using WrenCore, WrenDists, WrenOpt
import Distributions as D
import Enzyme, ForwardDiff, Reactant
Reactant.allowscalar(false)

@wren function measurements(y)
    m ~ Normal()
    s ~ Exponential()
    for i in eachindex(y)
        @observe y[i] ~ D.Normal(m, s)
    end
end

@wren function coins(prior)
    p ~ prior
    @iid y ~ D.Bernoulli(p) size=3
end

@testset "Supplied priors and conjugate counts" begin
    @wren function trials(prior, n)
        p ~ prior
        x ~ D.Binomial(n, p)
        g ~ D.Geometric(p)
        y ~ D.NegativeBinomial(1.5, p)
    end
    counts(n) = trials(D.Beta(2.0), n) | (; x=2, g=1, y=4)
    v = VarNamedTuple(p=0.25)
    for (m, law) in (
        (coins(D.Beta(2.0)) | (; y=trues(3)), Beta(5.0, 2.0)),
        (counts(6), Beta(6.5, 11.0)),
    )
        score = logdensityof(law, 0.25)
        @test logjoint(posterior(m), v) ≈ score
        @test logjoint(marginalize(m).model, Xoshiro(1)) ≈ logjoint(m, v) - score
    end
    @test_throws ArgumentError posterior(counts(10_001))
    @wren function reading(prior)
        μ ~ prior
        y ~ Normal(μ, 1.0)
    end
    @test_throws ArgumentError posterior(reading(D.Normal(0.5, 0.0)) | (; y=1.5))
end

@wren function counts(y)
    r ~ Exponential()
    @observe @iid y ~ D.Poisson(r)
end

@wren function failures(y)
    p ~ Beta(2.0, 3.0)
    r ~ Exponential()
    @observe @iid y ~ D.Binomial(8, p)
    @observe @iid y ~ D.Geometric(p)
    @observe @iid y ~ D.NegativeBinomial(1.5, p)
    @observe @iid y ~ D.NegativeBinomial(r, p)
end

@wren function mixture(y)
    m ~ Normal()
    s ~ Exponential()
    p ~ Beta()
    @observe @iid y ~ D.MixtureModel([D.Normal(m, s), D.Normal(-m, 1.0)], [p, 1-p])
end

@wren function overdispersed(y, r)
    p ~ Beta()
    @observe @iid y ~ D.NegativeBinomial(r, p)
end

@wren function three_components(y)
    m ~ Normal()
    @observe @iid y ~ D.MixtureModel([D.Normal(m), D.Normal(-m), D.Normal(0.0, 2.0)])
end

@wren function readings(y)
    m ~ Normal()
    s ~ Exponential()
    @observe @iid y ~ D.Normal(m, s)
end

@wren function line(x, y)
    a ~ D.Normal()
    b ~ D.Normal(0.0, 2.0)
    s ~ D.Exponential()
    for i in eachindex(y)
        @observe y[i] ~ D.Normal(a + b*x[i], s)
    end
    @track noise = D.Normal(a, s)
    return (a, b, s)
end

@wren function late_scale(x, y)
    b ~ Normal()
    μ = b .* x
    s ~ Exponential()
    for i in eachindex(y)
        @observe y[i] ~ D.Normal(μ[i], s)
    end
end

@wren function duration(y)
    s ~ D.LogNormal()
    @observe y ~ D.Exponential(s)
end

@wren function labels(y, α)
    p ~ Dirichlet(α)
    @observe @iid y ~ D.Categorical(p)
end

@wren function positive(y)
    s ~ Exponential()
    @observe @iid y ~ D.Gamma(2.0, s)
    @observe @iid y ~ D.Exponential(s)
    @observe @iid y ~ D.LogNormal(0.0, s)
    @observe @iid y ~ D.Beta(s)
end

@wren function locations(y)
    m ~ Normal()
    @observe @iid y ~ D.Laplace(m, 1.5)
    @observe @iid y ~ D.Cauchy(m, 2.0)
end

@testset "Distributions likelihoods" begin
    discrete = failures([0, 1, 2, 0, 0, 1])
    normal = measurements([1.0, 1.5, 2.0])
    flips = coins(D.Beta(2.0, 3.0)) | (; y=trues(3))
    events = counts([0, 2, 4])
    x = collect(range(-1.0, 1.0; length=16))
    data = line(x, x .^ 2)
    durations = duration(0.75)
    bounded = positive([0.1, 0.3, 0.8])
    for (m, point) in (
        (mixture([0.0, 1.0, -2.0, 1.0]), VarNamedTuple(m=0.2, s=0.6, p=0.3)),
        (mixture([0.0, 1.0, 0.0, 1.0, 0.0]), VarNamedTuple(m=0.0, s=1.0, p=0.5)),
        (three_components([0.0, 1.0, 0.0, 1.0, 0.0]), VarNamedTuple(m=0.25)),
        (discrete, VarNamedTuple(p=0.25, r=2.3)),
        (normal, VarNamedTuple(m=0.2, s=1.5)),
        (flips, VarNamedTuple(p=0.3)),
        (events, VarNamedTuple(r=2.5)),
        (data, VarNamedTuple(a=0.1, b=1.2, s=0.8)),
        (bounded, VarNamedTuple(s=1.25)),
        (bounded, VarNamedTuple(s=100.0)),
        (durations, VarNamedTuple(s=0.25)),
        (labels([1, 2, 1, 1, 2], [1.0, 2.0]), VarNamedTuple(p=[0.6, 0.4])),
        (locations([1.0, 1.0, 2.0, 2.0]), VarNamedTuple(m=0.25)),
    )
        fast = optimize_model(m)
        @test fast !== m
        ref = VecModel(m, AutoForwardDiff(); latent_source=FromValues(point))
        devices = m === data || m === bounded || m === durations || m === discrete
        for ad in (devices ? (DEFAULT_AD, REACTANT_AD) : (DEFAULT_AD,))
            vm = VecModel(fast, ad; latent_source=FromValues(point))
            for z in (ref.sample, ref.sample .+ 0.4)
                expected, gradient = lp_and_grad(ref, z)
                actual, result = lp_and_grad(vm, z)
                @test typeof((actual, result)) === typeof((expected, gradient))
                @test actual ≈ expected
                @test result ≈ gradient
            end
        end
    end
    point = VarNamedTuple(p=1.0, r=2.3)
    @test isequal(
        loglikelihood(optimize_model(discrete), point),
        loglikelihood(discrete, point),
    )
    for point in (VarNamedTuple(m=1.0, s=0.0, p=0.4), VarNamedTuple(m=0.0, s=1.0, p=0.0))
        m = mixture([0.0, 1.0, 0.0, 1.0])
        @test isequal(loglikelihood(optimize_model(m), point), loglikelihood(m, point))
    end
    for m in (overdispersed([0, 0], 1e308), overdispersed(fill(typemax(Int), 2), 1.5))
        @test optimize_model(m) === m
    end
    invalid_counts = failures([-1, 2])
    @test optimize_model(invalid_counts) === invalid_counts
    fast = optimize_model(data)
    @test any(stmt -> Meta.isexpr(stmt, :for), WrenOpt.explain(fast).rewritten)
    @test length(WrenOpt.explain(bounded).rewritten) == 4
    raw = simulate(data, Xoshiro(458))
    opt = simulate(fast, Xoshiro(458))
    @test return_value(opt) === return_value(raw)
    @test tracked_quantities(opt) == tracked_quantities(raw)
    @test_throws DomainError loglikelihood(fast, VarNamedTuple(a=0.1, b=1.2, s=-1.0))
    point = VarNamedTuple(a=0.1, b=1.2, s=0.0)
    @test loglikelihood(fast, point) == loglikelihood(data, point)
    for (a, b, y) in ((1e16, 1.0, 1e16), (1e16, -1e16, 1.0))
        offset = line(ones(8), fill(y, 8))
        point = VarNamedTuple(; a, b, s=1.0)
        @test loglikelihood(optimize_model(offset), point) ≈ loglikelihood(offset, point)
    end
    exact = line(ones(8), fill(0.1+0.2, 8))
    point = VarNamedTuple(a=0.1, b=0.2, s=1e-6)
    vm = VecModel(optimize_model(exact), DEFAULT_AD; latent_source=FromValues(point))
    @test last(lp_and_grad(vm, vm.sample))[1:2] ≈ [-0.1, -0.05]
    later = late_scale(x, x .^ 2)
    point = VarNamedTuple(b=1.0, s=2.0)
    @test loglikelihood(optimize_model(later), point) ≈ loglikelihood(later, point)
    @test isnan(loglikelihood(optimize_model(duration(NaN)), VarNamedTuple(s=1.0)))
    @test loglikelihood(optimize_model(flips), VarNamedTuple(p=1.0)) == 0
    tails = coins(D.Beta(2.0, 3.0)) | (; y=falses(3))
    @test loglikelihood(optimize_model(tails), VarNamedTuple(p=eps()/4)) == 0
    @test_throws DomainError loglikelihood(optimize_model(flips), VarNamedTuple(p=1.1))
    @test loglikelihood(optimize_model(events), VarNamedTuple(r=0.0)) == -Inf
    @test loglikelihood(
        optimize_model(measurements(ones(3))),
        VarNamedTuple(m=1.0, s=0.0),
    ) == Inf
    tiny = measurements([0.0, 2e-200])
    point = VarNamedTuple(m=1.e-200, s=1.e-200)
    @test loglikelihood(optimize_model(tiny), point) == loglikelihood(tiny, point)
    extreme = readings(zeros(3))
    point = VarNamedTuple(m=1e155, s=1e154)
    @test isequal(
        loglikelihood(optimize_model(extreme), point),
        loglikelihood(extreme, point),
    )
    # The scale prior is positive, but exp(-800) is zero in Float64.
    for (model, x, expected) in (
        (line(ones(8), zeros(8)), [1.0, 0.0, -800.0], -Inf),
        (measurements(zeros(3)), [0.0, -800.0], Inf),
        (positive(fill(1e-100, 2)), [log(1e250)], -Inf),
    )
        ref = VecModel(model, AutoForwardDiff())
        vm = VecModel(optimize_model(model), REACTANT_AD)
        @test lp(vm, x) == lp(ref, x) == expected
    end
    large = counts(fill(10^17, 2))
    @test optimize_model(large) === large
    invalid = counts([1.5, 2.0])
    @test optimize_model(invalid) === invalid
end

end
