module WrenPosteriorDBTests

@info "testing posteriordb.jl"

import DifferentiationInterface as DI
import ForwardDiff
import Enzyme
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
        @test isfinite(logjoint(model, parameters(model, StableRNG(468))))

        vm = VecModel(model, DI.AutoForwardDiff())
        v = vector_parameters(vm, StableRNG(468))
        @test length(v) == vm.dimension
        logp, grad = lp_and_grad(vm, v)
        @test isfinite(logp)
        @test length(grad) == length(v)
        @test all(isfinite, grad)
    end

    @test_throws ArgumentError posteriordb_model("not-a-posterior")

    @testset "equal mixture components split the gradient" begin
        model = posteriordb_model("normal_2-normal_mixture")
        vm = VecModel(model, DEFAULT_AD)
        # At equal means and weights each component gets half the score.
        score = sum(conditioned(model).y) / 2
        @test last(lp_and_grad(vm, zeros(3))) ≈ [0, score, score]
    end
end

end # module WrenPosteriorDBTests
