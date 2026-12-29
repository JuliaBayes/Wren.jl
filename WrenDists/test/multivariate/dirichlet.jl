using WrenDists
using WrenDists: logdensityof, test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Test

const RUN_REACTANT = !Sys.iswindows()

if RUN_REACTANT
    using Reactant
end

test_dist(
    "Dirichlet",
    WrenDists.Dirichlet([2.0, 3.0, 1.0]),
    Distributions.Dirichlet([2.0, 3.0, 1.0]);
    plaice_zero_allocs=(to_vec, from_vec),
    # https://github.com/JuliaDiff/ReverseDiff.jl/issues/289
    skipped_adtypes=["ReverseDiff", "ReverseDiffCpl"],
    # α != 1 to avoid xlogy(0, x) gradient disagreement across AD backends
    other_ad_testcases=(
        let f(x) = logdensityof(WrenDists.Dirichlet(x), [0.3, 0.5, 0.2])
            ADTestCase(f, [2.0, 3.0, 1.5], (), ("ReverseDiff", "ReverseDiffCpl"))
        end,
    ),
)

@testset "Repeated Dirichlet draws" begin
    product(a, dims) =
        WrenDists.Independent(WrenDists.Repeated(WrenDists.Dirichlet(a), dims))
    for T in (Float32, Float64)
        a = T[2, 1, 3]
        x = T[0.2 0.3; 0.3 0.4; 0.5 0.3]
        expected = sum(c -> logdensityof(WrenDists.Dirichlet(a), c), eachcol(x))
        actual = logdensityof(product(a, (2,)), x)
        @test actual isa T
        @test actual ≈ expected
        @test logdensityof(product(a, (1, 2)), reshape(x, 3, 1, 2)) ≈ expected
        @test logdensityof(product(a, (0,)), x[:, 1:0]) === zero(T)
        @test logdensityof(product(a, ()), x[:, 1]) ≈
              logdensityof(WrenDists.Dirichlet(a), x[:, 1])
        @test logdensityof(product(-a, (2,)), x) == -Inf
        @test isfinite(logdensityof(product(a, (2,)), T[0.5 0.5; 0 0; 0.5 0.5]))
        @test logdensityof(product(a, (2,)), x ./ 2) == -Inf
        @test_throws DimensionMismatch logdensityof(product(a, (3,)), x)
    end
    x = [0.2 0.3; 0.3 0.4; 0.5 0.3]
    f(a) = logdensityof(product(a, (2,)), x)
    a = [2.0, 1.0, 3.0]
    expected =
        vec(sum(log, x; dims=2)) - 2 .* (WrenDists.digamma.(a) .- WrenDists.digamma(sum(a)))
    @test ForwardDiff.gradient(f, a) ≈ expected
end

@static if RUN_REACTANT
    @testset "Dirichlet sampling with Reactant" begin
        rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[468, 469]))
        d = WrenDists.Dirichlet(ones(5))
        draw = Reactant.@compile rand(rng, d)
        x = Array(draw(rng, d))
        @test all(>(0), x)
        @test sum(x) ≈ 1
        @test !allequal(x)
        @test Array(draw(rng, d)) != x
    end
end
