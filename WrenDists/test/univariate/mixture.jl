using WrenDists
using ForwardDiff, Plaice, Random, Test
import DifferentiationInterface as DI
import Distributions, Enzyme, Mooncake, ReverseDiff

if !Sys.iswindows()
    import Reactant
end

WrenDists.test_dist(
    "Mixture",
    Mixture([0.3, 0.7], Normal, [-1.0, 2.0]),
    Distributions.MixtureModel(Distributions.Normal.([-1.0, 2.0]), [0.3, 0.7]),
)
WrenDists.test_dist(
    "Normal and Laplace mixture",
    Mixture([0.2, 0.3, 0.5], (Normal(-1.0), Laplace(), Normal(2.0))),
    Distributions.MixtureModel(
        [Distributions.Normal(-1.0), Distributions.Laplace(), Distributions.Normal(2.0)],
        [0.2, 0.3, 0.5],
    ),
)
WrenDists.test_dist(
    "Exponential and LogNormal mixture",
    Mixture([0.4, 0.6], (Exponential(), LogNormal())),
    Distributions.MixtureModel(
        [Distributions.Exponential(), Distributions.LogNormal()],
        [0.4, 0.6],
    ),
)

@testset "Mixture" begin
    @testset "invalid parameters" begin
        for d in (
            Mixture(Float64[], ()),
            Mixture([1.0], (Normal(), Normal())),
            Mixture([-0.5, 1.5], (Normal(), Normal())),
            Mixture([0.3, 0.3], (Normal(), Normal())),
            Mixture([0.5, 0.5], (Normal(), Bernoulli())),
        )
            @test logdensityof(d, 0.0) == -Inf
            iid = WrenDists.Independent(WrenDists.Repeated(d, (2,)))
            @test logdensityof(iid, zeros(2)) == -Inf
        end
    end
    @testset "component support and tails" begin
        d = Mixture([0.25, 0.75], (Beta(2.0, 2.0), Normal()))
        @test logdensityof(d, -1.0) ≈ log(0.75) + logdensityof(Normal(), -1.0)
        counts = Mixture([0.3, 0.7], (Bernoulli(), Poisson(2.0)))
        @test logdensityof(counts, 2) ≈ log(0.7) + logdensityof(Poisson(2.0), 2)
        @test logdensityof(counts, -1) == -Inf
        tail = Mixture(Float32[0, 0.25, 0.75], Normal.(Float32[50, 0, 1]))
        @test logdensityof(tail, 50.0f0) ≈ log(0.75f0) + logdensityof(Normal(1.0f0), 50.0f0)
    end

    @testset "each draw selects a component" begin
        d = Mixture([0.75, 0.25], Bernoulli.([0.0, 1.0]))
        y = rand(Xoshiro(459), d, 1024)
        @test abs(sum(y) - length(y) * 0.25) < 5 * sqrt(length(y) * 0.25 * 0.75)
        narrow = Uniform(1 + 1e-10, 1 + 2e-10)
        d = Mixture(Float32[1, 0], (narrow, Normal()))
        @test all(x -> isfinite(logdensityof(narrow, x)), rand(Xoshiro(459), d, 8))
    end

    @testset "weight, mean and scale gradients" begin
        function f(p)
            w, μ, σ = p
            return logdensityof(Mixture([w, 1 - w], (Normal(μ, σ), Normal())), 2.0)
        end
        # Both standardized residuals are two. The first density is half the second.
        @test DI.gradient(f, DI.AutoEnzyme(), [0.5, -2.0, 2.0]) ≈ [-2/3, 1/3, 1/2]
        # Identical components give the same density even at the simplex boundary.
        tie(p) = logdensityof(Mixture([p[1], 1 - p[1]], (Normal(), Normal())), 0.0)
        @test DI.gradient(tie, DI.AutoEnzyme(), [0.0]) == [0.0]
        @test ForwardDiff.gradient(tie, [1.0]) == [0.0]
        rate(λ) = logdensityof(Mixture([1.0], (Poisson{Int}(λ),)), 1)
        @test ForwardDiff.derivative(rate, 2.0) ≈ -0.5
    end

    @testset "latent support is independent of the AD number type" begin
        function positive(z)
            d = Mixture([0.5, 0.5], (Exponential(), Exponential(exp(z))))
            return Plaice.from_unconstrained_vec(d)([z - 1])
        end
        @test ForwardDiff.derivative(positive, 0.0) ≈ exp(-1)
        bounded = Mixture([0.5, 0.5], [Uniform(5, 7), Uniform(6, 8)])
        @test Plaice.from_unconstrained_vec(bounded)([0.0]) ≈ 6.5
        mixed = Mixture([0.5, 0.5], (Beta(2.0, 2.0), Gamma(2.0)))
        @test Plaice.from_unconstrained_vec(mixed)([-1.0]) ≈ exp(-1)
    end
end
