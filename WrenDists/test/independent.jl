using WrenDists
using WrenDists: logdensityof, test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Random: Xoshiro
using Test

const RUN_REACTANT = !Sys.iswindows()

if RUN_REACTANT
    using Reactant
end

@static if RUN_REACTANT
    @testset "IID sampling with Reactant" begin
        Reactant.allowscalar(false)
        make_rng() = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[468, 469]))
        iid(dist, dims) = WrenDists.Independent(WrenDists.Repeated(dist, dims))
        for dist in (
            WrenDists.Exponential(2.0f0),
            WrenDists.LogNormal(),
            WrenDists.Bernoulli(),
            WrenDists.BernoulliLogit(),
            WrenDists.Laplace(),
            WrenDists.Beta(2.0, 3.0),
            WrenDists.Poisson{Int}(3.0),
            WrenDists.PoissonLog(log(40.0f0)),
            WrenDists.NegativeBinomial(2.5, 0.3),
        )
            d = iid(dist, (2, 32))
            rng = make_rng()
            draw = Reactant.@compile rand(rng, d)
            x = Array(draw(rng, d))
            @test size(x) == (2, 32)
            @test eltype(x) == eltype(dist)
            @test !allequal(x)
            @test Array(draw(rng, d)) != x
            @test Array(draw(make_rng(), d)) == x
        end

        native_rng = Xoshiro(468)
        d = iid(WrenDists.Laplace(), (8,))
        draw_native = Reactant.@compile rand(native_rng, d)
        @test !allequal(Array(draw_native(native_rng, d)))

        rng = make_rng()
        counts(rng, p) = rand(rng, iid(WrenDists.Binomial(3, p), (4,)))
        p = Reactant.to_rarray(0.0f0; track_numbers=true)
        draw_counts = Reactant.@compile counts(rng, p)
        @test Array(draw_counts(rng, p)) == zeros(Float32, 4)
        p = Reactant.to_rarray(1.0f0; track_numbers=true)
        @test Array(draw_counts(rng, p)) == fill(3.0f0, 4)

        failures(rng, p) = rand(rng, iid(WrenDists.NegativeBinomial(0.5f0, p), (4096,)))
        draw_failures = Reactant.@compile failures(rng, p)
        @test all(iszero, Array(draw_failures(rng, p)))
        p = Reactant.to_rarray(0.25f0; track_numbers=true)
        x = Array(draw_failures(rng, p))
        # P(X = 0) = p^r = 1/2. Allow six standard deviations.
        @test count(iszero, x) ≈ 2048 atol = 192

        large = iid(WrenDists.Poisson{Int64}(1.0e17), (64,))
        x = Array(Reactant.@jit rand(rng, large))
        @test any(isodd, x) && any(iseven, x)

        empty_dist = iid(WrenDists.Laplace(), (0, 2))
        draw_empty = Reactant.@compile rand(rng, empty_dist)
        @test size(draw_empty(rng, empty_dist)) == (0, 2)
    end
end

# Independent
test_dist(
    "Independent single type",
    WrenDists.Independent([
        WrenDists.Normal(1.0, 2.0),
        WrenDists.Normal(0.0, 1.0),
        WrenDists.Normal(3.0, 0.5),
    ]),
    Distributions.product_distribution([
        Distributions.Normal(1.0, 2.0),
        Distributions.Normal(0.0, 1.0),
        Distributions.Normal(3.0, 0.5),
    ]);
    test_reactant=RUN_REACTANT,
    other_ad_testcases=(
        let
            f(x) = logdensityof(
                WrenDists.Independent([
                    WrenDists.Normal(x[1], x[2]),
                    WrenDists.Normal(x[3], x[4]),
                    WrenDists.Normal(x[5], x[6]),
                ]),
                [0.5, 0.5, 0.5],
            )
            ADTestCase(f, [1.0, 2.0, 0.0, 1.0, 3.0, 0.5], (), ())
        end,
    ),
)

# independent() with a heterogeneous array is very problematic. For example,
#
# rand and logdensityof are type-unstable
#
# The bijectors are type unstable
#
# ReverseDiff: errors with the 'type does not have a definite number of fields' error
# https://github.com/JuliaDiff/ReverseDiff.jl/issues/289
#
# Enzyme: Doesn't like the type instability.
#
# test_dist(
#     "Independent multiple types",
#     WrenDists.Independent(WrenDists.UnivariateDist[WrenDists.Normal(0.0, 1.0), WrenDists.Exponential(2.0), WrenDists.Beta(2.0, 3.0)]),
#     Distributions.product_distribution(Distributions.UnivariateDistribution[Distributions.Normal(0.0, 1.0), Distributions.Exponential(2.0), Distributions.Beta(2.0, 3.0)]);
# )
