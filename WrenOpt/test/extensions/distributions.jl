module WrenOptDistributionsTests

using Test
using WrenCore, WrenDists, WrenOpt
import Distributions as D
import Enzyme, ForwardDiff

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

@wren function counts(y)
    r ~ Exponential()
    @observe @iid y ~ D.Poisson(r)
end

@wren function readings(y)
    m ~ Normal()
    s ~ Exponential()
    @observe @iid y ~ D.Normal(m, s)
end

@testset "Distributions likelihoods" begin
    normal = measurements([1.0, 1.5, 2.0])
    flips = coins(D.Beta(2.0, 3.0)) | (; y=trues(3))
    events = counts([0, 2, 4])
    for (m, point) in (
        (normal, VarNamedTuple(m=0.2, s=1.5)),
        (flips, VarNamedTuple(p=0.3)),
        (events, VarNamedTuple(r=2.5)),
    )
        fast = optimize_model(m)
        @test fast !== m
        ref = VecModel(m, AutoForwardDiff(); latent_source=FromValues(point))
        vm = VecModel(fast, DEFAULT_AD; latent_source=FromValues(point))
        for z in (ref.sample, ref.sample .+ 0.4)
            expected, gradient = lp_and_grad(ref, z)
            actual, result = lp_and_grad(vm, z)
            @test actual ≈ expected
            @test result ≈ gradient
        end
    end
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
    large = counts(fill(10^17, 2))
    @test optimize_model(large) === large
    invalid = counts([1.5, 2.0])
    @test optimize_model(invalid) === invalid
end

end
