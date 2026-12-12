module WrenPosteriorDBTests

@info "testing posteriordb.jl"

import DifferentiationInterface as DI
import ForwardDiff
using PosteriorDB: PosteriorDB
using StableRNGs
using Test
using WrenCore
using WrenDists: WrenDists

# Models that are too slow to test here. prideprejudice_paragraph-ldaK5 has ~15,500
# parameters, so a single ForwardDiff gradient takes over 30 seconds. It uses the same Wren
# model as prideprejudice_chapter-ldaK5, which is tested, just with different data.
const SKIPPED_MODELS = ("prideprejudice_paragraph-ldaK5",)

@testset "posteriordb.jl" begin
    @testset "$name" for name in setdiff(available_posteriordb_models(), SKIPPED_MODELS)
        model = posteriordb_model(name)
        # Evaluate at a Stan-style initial point rather than a prior draw: some PosteriorDB
        # priors (e.g. dugongs' Gamma(0.0001, 10000)) are so vague that prior draws often
        # aren't finite in Float64.
        @test isfinite(
            logjoint(model, parameters(model, FromUnconstrainedInterval(StableRNG(468)))),
        )

        vm = VecModel(model, DI.AutoForwardDiff())
        v = vector_parameters(vm, FromUnconstrainedInterval(StableRNG(468)))
        @test length(v) == vm.dimension
        logp, grad = lp_and_grad(vm, v)
        @test isfinite(logp)
        @test length(grad) == length(v)
        @test all(isfinite, grad)
    end

    @test_throws ArgumentError posteriordb_model("not-a-posterior")
end

end # module WrenPosteriorDBTests
