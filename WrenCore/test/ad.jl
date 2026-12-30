module WrenADTests

@info "testing ad.jl"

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
        result = benchmark_model(ad_model(), AutoForwardDiff(); seconds=0.1)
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

        result = @bmodel ad_model() AutoForwardDiff() extras=true
        @test result isa BenchmarkResult
        @test result.parameters_bench.time > 0
        @test result.logjoint_bench.time > 0
        @test result.lp_bench.time > 0
        @test result.lp_and_grad_bench.time > 0
    end

    @testset "reduce_copies" begin
        # `x` is written to and then read, so skipping its copy gives wrong gradients with
        # Enzyme (see #69). `y` is only read, but is copied because of `eachindex(y)`.
        @wren function reduce_model(x, y)
            @batch for i in eachindex(y)
                x[i] ~ WrenDists.Normal()
                @observe y[i] ~ WrenDists.Normal(x[i])
            end
        end
        model = reduce_model(zeros(5), randn(Xoshiro(468), 5))
        @test WrenCore._copied_args(model) == (:x, :y)

        reduced = reduce_copies(model, AutoEnzyme(; mode=Reverse); verbose=false)
        @test WrenCore._copied_args(reduced) == (:x,)
        @test reduced.evaluation_fn === model.evaluation_fn
    end

    @testset "submodel copies depend on the parent likelihood" begin
        @wren function inner(x, μ)
            @batch for i in eachindex(μ)
                x[i] ~ WrenDists.Normal(μ[i])
            end
            return x
        end
        @wren function middle(child)
            return a ~ child
        end
        @wren function outer(child)
            values = b ~ child
            @addloglikelihood -sum(abs2, values)
        end

        μ = [1.0, -0.5, 0.25]
        x = [0.5, 1.0, -1.0]
        model = inner(zeros(3), μ)
        # Only the parent reads x after the child writes to it.
        standalone = reduce_copies(model, DEFAULT_AD; verbose=false)
        @test isempty(WrenCore._copied_args(standalone))
        for child in (model, standalone)
            vm = VecModel(outer(middle(child)), DEFAULT_AD)
            @test WrenCore._copied_args(vm.model.args.child.args.child) == (:x,)
            @test last(lp_and_grad(vm, x)) ≈ μ - 3x
        end
        @test WrenCore._copied_args(model) == (:x, :μ)

        @testset "submodel inside a tuple argument" begin
            @wren function outer_tuple(nt)
                values = b ~ nt.c[1]
                @addloglikelihood -sum(abs2, values)
            end
            for child in (model, standalone)
                vm = VecModel(outer_tuple((; c=(child,))), DEFAULT_AD)
                @test WrenCore._copied_args(vm.model.args.nt.c[1]) == (:x,)
                @test last(lp_and_grad(vm, x)) ≈ μ - 3x
            end
        end
    end
end

end # module WrenADTests
