module WrenAliasingTests

@info "testing aliasing.jl"

using WrenCore
using Distributions
using ForwardDiff, ReverseDiff, Mooncake, Enzyme
using Chairmarks
using Test
using Random: Xoshiro

# Submodels need to be defined at top level so that they're visible.
@wren function takes_namedtuple(p)
    @addloglikelihood -p.b * sum(abs2, p.a)
end
@wren function passes_namedtuple()
    x ~ MvNormal(zeros(3), I)
    s ~ takes_namedtuple((a=view(x, 1:2), b=x[3]))
end

@testset "aliasing.jl" begin
    @testset "type stability of _copy_on_model_evaluation_enzyme" begin
        @inferred WrenCore._copy_on_model_evaluation_enzyme(1)
        @inferred WrenCore._copy_on_model_evaluation_enzyme(:hello)
        @inferred WrenCore._copy_on_model_evaluation_enzyme("hello")
        @inferred WrenCore._copy_on_model_evaluation_enzyme(randn(10))
        @inferred WrenCore._copy_on_model_evaluation_enzyme(view(randn(10), 1:5))
        @inferred WrenCore._copy_on_model_evaluation_enzyme(view(fill("hi", 10), 1:5))
    end

    @testset "model construction copies args" begin
        @wren function fassume(x)
            a ~ Normal()
            for i in eachindex(x)
                x[i] ~ Normal(a)
            end
        end
        @wren function fobserve(x)
            a ~ Normal()
            for i in eachindex(x)
                @observe x[i] ~ Normal(a)
            end
        end

        x = randn(10)
        xcopy = deepcopy(x)

        @testset "assumed x" begin
            model = fassume(x)
            @test model.args.x !== x # Should be copied.
            parameters(model) # Run the model
            # Contents should not have been modified, because the model writes
            # into a copy of x.
            @test x == xcopy
        end

        @testset "observed x" begin
            model = fobserve(x)
            @test model.args.x !== x
            parameters(model)
            @test x == xcopy
        end

        @testset "conditioned x" begin
            model = fassume(x) | (; x=x)
            @test model.args.x !== x # Should be copied.
            @test model.conditioned.x === x # Should be the same.
            parameters(model) # Run the model
            # Contents should not have been modified, because conditioned values are
            # read-only.
            @test x == xcopy
        end
    end

    @testset "model construction preserves argument types" begin
        # `copy` on an AbstractArray subtype like this returns a plain Array.
        struct WrappedMatrix <: AbstractMatrix{Float64}
            data::Matrix{Float64}
        end
        Base.size(w::WrappedMatrix) = size(w.data)
        Base.getindex(w::WrappedMatrix, i::Int, j::Int) = w.data[i, j]

        @wren returns_arg(x) = x

        w = WrappedMatrix(ones(2, 2))
        for (arg, get) in ((w, identity), ((; a=w), first), ((w,), first))
            copied = get(return_value(returns_arg(arg)))
            @test copied isa WrappedMatrix
            @test copied == w
            @test copied.data !== w.data
        end
    end

    @testset "model construction doesn't copy parents of views" begin
        @wren returns_arg(x) = x

        parent_array = zeros(10_000)
        v = view(parent_array, 1:2)
        for arg in (v, reshape(v, 2, 1), (; a=v), (v,), (; a=(v, 1.0)))
            returned = return_value(returns_arg(arg))
            @test Base.summarysize(returned) < sizeof(parent_array)
        end
    end

    @testset "model evaluation doesn't usually copy args" begin
        # Unless under Enzyme, but that isn't tested here.
        @wren function fmutates(x)
            x[1] += 1.0
            return x[1]
        end

        X = [0.0] # should never be mutated
        model = fmutates(X)

        @test model.args.x[1] == 0.0
        parameters(model)
        @test model.args.x[1] == 1.0
        parameters(model)
        @test model.args.x[1] == 2.0
        @test X[1] == 0.0 # Original array should not have been modified
    end

    @testset "AD primal never copies args" begin
        @wren function fmutates(x)
            a ~ Normal() # needs to not be an empty model
            x[1] += 1.0
            return x[1]
        end

        model = fmutates(zeros(1000))
        @testset "$(nameof(typeof(adtype)))" for adtype in (
            AutoForwardDiff(),
            AutoReverseDiff(),
            AutoReverseDiff(; compile=true),
            AutoMooncake(),
            AutoEnzyme(; mode=Forward),
            AutoEnzyme(; mode=Reverse),
        )
            vm = VecModel(model, adtype)

            x_orig = vm.model.args.x[1]
            params = vector_parameters(vm)
            @test vm.model.args.x[1] > x_orig

            x_orig = vm.model.args.x[1]
            lp(vm, params)
            @test vm.model.args.x[1] > x_orig

            # For non-Enzyme gradients, it should always be guaranteed that the copy is
            # elided. The problem with testing mutation behaviour is that it's not always
            # visible to the caller: for example Mooncake 'undoes' mutation on the reverse
            # pass. So we have to test this indirectly via allocations.
            #
            # In fact, it's likely that this test will pass for Enzyme as well, but that's
            # only because of `reduce_copies` instead of a guarantee from Wren to not
            # perform the copy. So we don't test that here.
            if !(adtype isa AutoEnzyme)
                bm = @b lp_and_grad($vm, $params)
                @test bm.bytes < sizeof(vm.model.args.x)
            end
        end
    end

    @testset "reduce_copies" begin
        @wren function f_redundant_copy(y)
            a ~ Normal()
            for i in eachindex(y)
                # y[i] ~ Normal(a) would cause allocations O(size(y)), which would
                # make the last test here fail.
                y[i] = a
            end
        end
        Y = randn(1000)
        model = f_redundant_copy(Y)
        @test WrenCore._copied_args(model) == (:y,)

        # Test that without `reduce_copies`, the copy is performed.
        vm = VecModel(model, WrenCore.DEFAULT_AD; reduce_copies=false)
        @test WrenCore._copied_args(vm.model) == (:y,)
        params = vector_parameters(vm)
        bm = @b lp_and_grad($vm, $params)
        @test bm.bytes >= sizeof(Y)

        # Test that with `reduce_copies`, the copy is elided.
        vm = VecModel(model, WrenCore.DEFAULT_AD; reduce_copies=true)
        @test WrenCore._copied_args(vm.model) == ()
        bm = @b lp_and_grad($vm, $params)
        @info bm.bytes
        @test bm.bytes < sizeof(Y)
    end

    @testset "copy set is kept when conditioning" begin
        # TODO(penelopeysm): This might change if we make conditioning smarter.
        # https://github.com/JuliaBayes/Wren.jl/issues/139
        @wren function cond_copies(x, y)
            a ~ Normal()
            x[1] ~ Normal(a)
            return x
        end
        model = cond_copies([0.0], [0.0])
        @test WrenCore._copied_args(model) == (:x,)
        conditioned_model = model | (; a=1.0)
        @test WrenCore._copied_args(conditioned_model) == (:x,)
        @test WrenCore._copied_args(decondition(conditioned_model)) == (:x,)
    end

    @testset "default and keyword arguments are copied like positional ones" begin
        @wren function kw_copies(x, y=[0.0]; z=[0.0], w=[0.0])
            a ~ Normal()
            y[1] ~ Normal(a)
            z[1] ~ Normal(a)
            b ~ Normal(y[1] + z[1])
        end
        model = kw_copies(1.0)
        @test WrenCore._copied_args(model) == (:y, :z)
        # Gradients are only right under Enzyme if the copies are actually made.
        vm_enzyme = VecModel(model, AutoEnzyme(; mode=Reverse); reduce_copies=false)
        vm_fd = VecModel(model, AutoForwardDiff())
        params = vector_parameters(vm_enzyme)
        @test lp_and_grad(vm_enzyme, params)[2] ≈ lp_and_grad(vm_fd, params)[2]
    end

    @testset "Enzyme gradient with a NamedTuple submodel argument" begin
        adtype = AutoEnzyme(; mode=Reverse)
        reference = WithBackend(AutoForwardDiff())
        @test test_ad(passes_namedtuple(), adtype; reference) isa Any
    end

    @testset "only arguments that can hold differentiable data are copied" begin
        maybe_copy(v) = WrenCore._maybe_copy_on_model_evaluation(
            EvalContext{true}(),
            Val((:v,)),
            Val(:v),
            v,
        )
        # Copied
        v = [1.0, 2.0]
        @test maybe_copy(v) !== v
        # Not copied
        for v in ([1, 2], [true, false], view([1, 2, 3], 1:2), 1, (1.0, 2.0))
            @test maybe_copy(v) === v
        end
        # Not in the copy set, so not copied even though it could hold differentiable data
        v = [1.0, 2.0]
        @test WrenCore._maybe_copy_on_model_evaluation(
            EvalContext{true}(),
            Val((:w,)),
            Val(:v),
            v,
        ) === v

        @testset "integer arrays are still copied on model construction" begin
            @wren function int_arg(z)
                a ~ Normal()
                return z
            end
            z = [1, 2]
            @test int_arg(z).args.z !== z
        end
    end
end

# Mutable records still need a deep copy, preserving aliases between elements while
# separating the model's state from the caller's state.
mutable struct MutableRecord
    value::Float64
end

@wren function mutate_shared(data)
    data[1].value += 1.0
    return data[2].value
end

@wren function mutate_nested(data)
    data[1].value[1] += 1.0
    return data[2].value[1]
end

@testset "Deep copies retain mutable element aliases" begin
    for as_view in (false, true), nested in (false, true)
        shared = nested ? (value=[0.0],) : MutableRecord(0.0)
        data = [shared, shared]
        data = as_view ? view(data, :) : data
        model = nested ? mutate_nested(data) : mutate_shared(data)
        result = return_value(model, FromPrior(Xoshiro(468)))
        @test result == 1.0
        @test (nested ? shared.value[1] : shared.value) == 0.0
    end
end

end
