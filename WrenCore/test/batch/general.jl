module WrenBatchGeneralTests

@info "testing batch/general.jl"

using Test
using Distributions: NegativeBinomial
using WrenCore
using WrenCore.TestUtils: test_model_equivalence
using WrenDists
using Enzyme

adtype = AutoEnzyme(; mode=Reverse)
fnormal(x) = Normal(x)
fcategorical(ps) = Categorical(ps)

@testset "general @batch properties" begin
    @testset "semantic invariance" begin
        # `@batch for ... end` should *always* have the same behaviour as `for ... end`

        @testset "sample" begin
            @wren function sample1(x)
                @batch force=true for i in 1:3
                    x[i] ~ Normal()
                end
            end
            @wren function sample2(x)
                for i in 1:3
                    x[i] ~ Normal()
                end
            end
            test_model_equivalence(sample1(zeros(3)), sample2(zeros(3)), adtype)
        end

        @testset "observe" begin
            @wren function observe1(x)
                a ~ Normal()
                @batch force=true for i in 1:3
                    @observe x[i] ~ Normal(a)
                end
            end
            @wren function observe2(x)
                a ~ Normal()
                for i in 1:3
                    @observe x[i] ~ Normal(a)
                end
            end
            test_model_equivalence(observe1(zeros(3)), observe2(zeros(3)), adtype)
        end

        @testset "conditioned" begin
            @wren function conditioned1(x)
                a ~ Normal()
                @batch force=true for i in 1:3
                    x[i] ~ Normal(a)
                end
            end
            @wren function conditioned2(x)
                a ~ Normal()
                for i in 1:3
                    x[i] ~ Normal(a)
                end
            end
            model1 = conditioned1(zeros(3)) | (; x=ones(3))
            model2 = conditioned2(zeros(3)) | (; x=ones(3))
            test_model_equivalence(model1, model2, adtype)
        end

        @testset "sample + observe" begin
            @wren function sample_observe1(x, y)
                @batch force=true for i in 1:3
                    x[i] ~ Normal()
                    @observe y[i] ~ Normal(x[i])
                end
            end
            @wren function sample_observe2(x, y)
                for i in 1:3
                    x[i] ~ Normal()
                    @observe y[i] ~ Normal(x[i])
                end
            end
            test_model_equivalence(
                sample_observe1(zeros(3), ones(3)),
                sample_observe2(zeros(3), ones(3)),
                adtype,
            )
        end
    end

    @testset "loop-carried dependencies" begin
        # https://github.com/JuliaBayes/Wren.jl/issues/433
        @wren function fixed_index()
            x = zeros(2)
            @batch for i in 1:2
                x[i] ~ Normal(x[1], 1.0)
            end
        end
        x = [2.0, 2.0]
        expected = logdensityof(Normal(), x[1]) + logdensityof(Normal(x[1]), x[2])
        @test logjoint(fixed_index(), VarNamedTuple(; x)) ≈ expected
        @test logjoint(fixed_index() | (; x), VarNamedTuple()) ≈ expected

        @testset "detection with force=true" begin
            # Batching is decided when the macro is expanded, so there's no need to run
            # the models.
            function expand_forced(loop)
                return macroexpand(@__MODULE__, :(@wren function f()
                    @batch force=true $loop
                end))
            end
            LoopDependencyError = WrenCore.CannotBatch{WrenCore.LoopDependency}

            # Independent iterations
            for loop in (
                :(
                    for i in 1:3
                        x[i] ~ Normal()
                    end
                ),
                :(
                    for i in 1:3
                        x[i] ~ Normal()
                        @observe y[i] ~ Normal(x[i], x[i])
                    end
                ),
                :(
                    for i in 1:3
                        k[i] ~ Categorical(p)
                        z[k[i]] ~ Normal()
                    end
                ),
                :(
                    for i in 1:3
                        x[i] ~ Normal()
                        x[i] ~ Normal()
                    end
                ),
                :(
                    for i in 1:3
                        x[i] ~ Normal()
                        x[i][j] ~ Normal()
                    end
                ),
                :(
                    for i in 1:3
                        x[i] ~ Normal()
                        @observe x[i] ~ Normal()
                    end
                ),
            )
                @test expand_forced(loop) isa Expr
            end

            # Dependent iterations
            for loop in (
                :(
                    for i in 2:3
                        x[i] ~ Normal(x[i-1])
                    end
                ),
                :(
                    for i in 2:3
                        x[i] ~ Normal()
                        y[i] ~ Normal(x[i], x[i-1])
                    end
                ),
                :(
                    for i in 1:3
                        x[i] ~ Normal(x[1])
                    end
                ),
                # read before being sampled in the same iteration
                :(
                    for i in 1:3
                        x[i] ~ Normal(x[i])
                    end
                ),
                :(
                    for i in 1:3
                        @observe y[i] ~ Normal(x[i])
                        x[i] ~ Normal()
                    end
                ),
                :(
                    for i in 1:3
                        k[i] ~ Categorical(p)
                        z[k[1]] ~ Normal()
                    end
                ),
            )
                @test_throws LoopDependencyError expand_forced(loop)
            end
        end

        @wren function observe_then_sample(y)
            x = zeros(2)
            @batch for i in 1:2
                @observe y[i] ~ Normal(x[1])
                x[i] ~ Normal()
            end
        end
        @test loglikelihood(observe_then_sample(x), VarNamedTuple(; x)) ≈ expected

        @wren function walk(n)
            sigma ~ Exponential(1.0)
            x = zeros(n)
            x[1] ~ Normal(0.0, sigma)
            @batch for t in 2:n
                x[t] ~ Normal(x[t-1], sigma)
            end
        end
        sigma = 0.5
        x = [0.1, 0.4, 0.0, -1.0, -1.2]
        expected =
            logdensityof(Exponential(1.0), sigma) +
            sum(logdensityof(Normal(0.0, sigma), dx) for dx in diff([0.0; x]))
        @test logjoint(walk(length(x)), VarNamedTuple(; sigma, x)) ≈ expected
    end

    @testset "@batch force=true" begin
        # This one fails (and must be run inside eval()) because it would hit the
        # compile-time fallback
        @test_throws LoadError eval(quote
            @wren function cannot_be_batched(x)
                @batch force=true for i in 1:3
                    x[i] ~ g(i + i)
                end
            end
        end)

        # This one fails (and needs simulate) because it would hit the runtime fallback
        @wren function no_batched_method(x, y)
            @batch force=true for i in 1:2
                x[i] ~ fnormal(y[i])
            end
        end
        @test_throws WrenCore.CannotBatch simulate(no_batched_method(zeros(2), [1.0, 2.0]))
    end

    @testset "keyword arguments" begin
        @wren function batch_kwargs(y, p)
            @batch for i in eachindex(y)
                y[i] ~ NegativeBinomial(2.0, p[i]; check_args=false)
            end
        end
        @wren function nobatch_kwargs(y, p)
            for i in eachindex(y)
                y[i] ~ NegativeBinomial(2.0, p[i]; check_args=false)
            end
        end
        test_model_equivalence(
            batch_kwargs(ones(3), [0.1, 0.2, 0.3]),
            nobatch_kwargs(ones(3), [0.1, 0.2, 0.3]),
            nothing,
        )
    end

    @testset "different examples of batchable syntax" begin
        # could really do with more examples here

        @testset "runtime fallback" begin
            @wren function batch_unknown(x, y)
                @batch for i in 1:2
                    x[i] ~ fnormal(y[i])
                end
            end
            @wren function nobatch_unknown(x, y)
                for i in 1:2
                    x[i] ~ fnormal(y[i])
                end
            end
            y = [1.0, 2.0]
            test_model_equivalence(
                batch_unknown(zeros(2), y),
                nobatch_unknown(zeros(2), y),
                adtype,
            )

            @wren function batch_unknown_vector(x, y)
                @batch for i in 1:2
                    x[i] ~ fnormal(y[i, 1])
                end
            end
            @wren function nobatch_unknown_vector(x, y)
                for i in 1:2
                    x[i] ~ fnormal(y[i, 1])
                end
            end
            y = [1.0 2.0; 3.0 4.0]
            test_model_equivalence(
                batch_unknown_vector(zeros(2), y),
                nobatch_unknown_vector(zeros(2), y),
                adtype,
            )

            # This test is a bit different, because Categorical is discrete, we have to make
            # x[i] observed to not annoy AD, and then add a dummy latent to make the model
            # non-empty.
            @wren function batch_unknown_matrix(x, y)
                a ~ Normal()
                @batch for i in 1:2
                    @observe x[i] ~ fcategorical(y[i, :])
                end
            end
            @wren function nobatch_unknown_matrix(x, y)
                a ~ Normal()
                for i in 1:2
                    @observe x[i] ~ fcategorical(y[i, :])
                end
            end
            x = [1, 2]
            y = [0.1 0.9; 0.8 0.2]
            test_model_equivalence(
                batch_unknown_matrix(x, y),
                nobatch_unknown_matrix(x, y),
                adtype,
            )
        end

        @testset "runtime fallback indices (issue #157)" begin
            @wren function batch_unknown_indices(y, indices)
                mu ~ iid(Normal(), length(y))
                @batch for i in indices
                    @observe y[i] ~ fnormal(mu[i])
                end
            end
            @wren function nobatch_unknown_indices(y, indices)
                mu ~ iid(Normal(), length(y))
                for i in indices
                    @observe y[i] ~ fnormal(mu[i])
                end
            end
            y = [0.0, 2.0, 3.0]
            for indices in ([2, 1], 2:3)
                test_model_equivalence(
                    batch_unknown_indices(y, indices),
                    nobatch_unknown_indices(y, indices),
                    adtype,
                )
            end
        end

        @testset "issue #79" begin
            # https://github.com/JuliaBayes/Wren.jl/issues/79
            @wren function batch_diagonal(x, y)
                @batch force=true for i in 1:2
                    x[i] ~ Normal(y[i, i])
                end
            end
            @wren function nobatch_diagonal(x, y)
                for i in 1:2
                    x[i] ~ Normal(y[i, i])
                end
            end
            y = [1.0 10.0; 20.0 2.0]
            test_model_equivalence(
                batch_diagonal(zeros(2), y),
                nobatch_diagonal(zeros(2), y),
                adtype,
            )
        end
    end

    @testset "failure modes" begin
        @testset "runtime batched fallback when arrays are sliced" begin
            @wren function fail_batch_slice(x, y)
                a ~ Normal()
                @batch for i in 1:2
                    @observe x[i] ~ fcategorical(y[i, :, 1])
                end
            end
            @wren function fail_nobatch_slice(x, y)
                a ~ Normal()
                for i in 1:2
                    @observe x[i] ~ fcategorical(y[i, :, 1])
                end
            end
            ps = [0.1 0.9; 0.8 0.2]
            ps = reshape(ps, 2, 2, 1)
            # Without batching it should be fine
            model = fail_nobatch_slice([1, 2], ps)
            @test parameters(model) isa Any
            # With batching this should throw
            model = fail_batch_slice([1, 2], ps)
            @test_throws "cannot safely unindex" parameters(model)
        end
    end
end

end # module WrenBatchGeneralTests
