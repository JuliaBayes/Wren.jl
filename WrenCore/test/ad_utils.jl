module WrenADUtilsTests

@info "testing ad_utils.jl"

using DifferentiationInterface: AutoForwardDiff, AutoReverseDiff
using Distributions
using Enzyme: Enzyme
using ForwardDiff
using ReverseDiff
using Random
using Test
using WrenCore
using WrenDists: WrenDists

@wren function ad_model()
    x ~ Normal()
    observation = 0.5
    @observe observation ~ Normal(x)
    return x
end

@testset "AD testing utilities" begin
    @testset "test_ad" begin
        result = test_ad(
            ad_model(),
            AutoReverseDiff();
            latent_source=FromPrior(Xoshiro(473)),
            verbose=false,
        )
        @test result isa ADTestResult
        @test result.lp_actual ≈ result.lp_expected
        @test result.grad_actual ≈ result.grad_expected
        @test occursin("correctness : passed", sprint(show, MIME"text/plain"(), result))
    end

    @testset "warns if testing AD backend against itself" begin
        @test_logs (:warn, r"against itself") test_ad(
            ad_model(),
            AutoForwardDiff();
            reference=WithBackend(AutoForwardDiff()),
            verbose=false,
        )
    end

    @testset "WithExpectedResult with `nothing` skips that check" begin
        result = test_ad(
            ad_model(),
            AutoForwardDiff();
            reference=WithExpectedResult(nothing, nothing),
            verbose=false,
        )
        @test result.lp_expected === nothing
        @test result.grad_expected === nothing
    end

    @testset "ADIncorrectException" begin
        # Intentionally provide a wrong reference gradient
        @test_throws ADIncorrectException test_ad(
            ad_model(),
            AutoForwardDiff();
            reference=WithExpectedResult(0.0, [0.0]),
            latent_source=FromPrior(Xoshiro(475)),
            verbose=false,
        )
        @test_throws ADIncorrectException test_ad(
            ad_model(),
            AutoForwardDiff();
            reference=WithExpectedResult(nothing, [1e6]),
            verbose=false,
        )
    end

    @testset "benchmark_model" begin
        result = benchmark_model(ad_model(); lp_and_grad=AutoForwardDiff(), seconds=0.1)
        @test result.parameters_bench === nothing
        @test result.logjoint_bench === nothing
        @test result.lp_bench.time > 0
        @test result.lp_and_grad_bench.time > 0

        result = benchmark_model(
            ad_model();
            latent_source=FromPrior(Xoshiro(474)),
            seconds=0.1,
            extras=true,
        )
        @test result isa BenchmarkResult
        @test result.parameters_bench.time > 0
        @test result.logjoint_bench.time > 0
        @test result.lp_bench.time > 0
        @test result.lp_and_grad_bench === nothing
    end

    @testset "@bmodel" begin
        result = @bmodel ad_model()
        @test result isa BenchmarkResult
        @test result.parameters_bench === nothing
        @test result.logjoint_bench === nothing
        @test result.lp_bench.time > 0
        @test result.lp_and_grad_bench === nothing

        result = @bmodel ad_model() AutoForwardDiff()
        @test result isa BenchmarkResult
        @test result.parameters_bench === nothing
        @test result.logjoint_bench === nothing
        @test result.lp_bench.time > 0
        @test result.lp_and_grad_bench.time > 0

        result = @bmodel ad_model() lp_and_grad=AutoForwardDiff() extras=true
        @test result isa BenchmarkResult
        @test result.parameters_bench.time > 0
        @test result.logjoint_bench.time > 0
        @test result.lp_bench.time > 0
        @test result.lp_and_grad_bench.time > 0
    end
end

end # module WrenADUtilsTests
