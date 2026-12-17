using Reactant: AbstractConcreteArray, AbstractConcreteNumber
import Reactant.Compiler: compile

# Tensor indexing supports traced indices and keeps slices traceable inside branches.
# https://github.com/EnzymeAD/Reactant.jl/issues/3830
WrenCore._maybe_view(value::Reactant.TracedRArray, indices...) = value[indices...]

struct CompiledPriorSimulation{S}
    seed::S
end

function (simulation::CompiledPriorSimulation)(model; kwargs...)
    return WrenCore.simulate(model, Reactant.ReactantRNG(copy(simulation.seed)); kwargs...)
end

function Reactant.Compiler.traced_getfield(simulation::CompiledPriorSimulation, field)
    seed = getfield(simulation, field)
    # The thunk supplies a fresh seed at execution time. Each call owns its RNG state.
    return Reactant.to_rarray(
        Reactant.TracedRandom.make_seed();
        client=Reactant.XLA.client(seed),
        device=Reactant.XLA.device(seed),
    )
end

function _simulation_device(model, client)
    seen = Reactant.OrderedIdDict()
    runtime = Reactant.XLA.runtime(client)
    Reactant.make_tracer(seen, model, (), Reactant.ConcreteToTraced; runtime)
    for value in keys(seen)
        value isa Union{AbstractConcreteArray,AbstractConcreteNumber} || continue
        return Reactant.Sharding.is_sharded(value) ? nothing : Reactant.XLA.device(value)
    end
    return nothing
end

function compile(
    ctx,
    f::typeof(WrenCore.simulate),
    args::Tuple{<:WrenCore.Model};
    kwargs...,
)
    # Keep exported signatures and leave seeding across processes to Reactant.
    if get(kwargs, :serializable, false) || Reactant.Distributed.num_processes() > 1
        return invoke(compile, Tuple{Any,Any,Any}, ctx, f, args; kwargs...)
    end
    client = @something get(kwargs, :client, nothing) Reactant.XLA.default_backend()
    device = _simulation_device(only(args), client)
    seed = Reactant.to_rarray(zeros(UInt64, 2); client, device)
    return compile(ctx, CompiledPriorSimulation(seed), args; kwargs..., client)
end

function _reactant_evaluation_fn(model::WrenCore.Model)
    # For Reactant, we can't use RGF because `Reactant.@trace` inside a model expands to a
    # closure. RGF then converts the closure into an OpaqueClosure which Reactant can't see
    # inside. This necessitates the present code where we:
    #
    # 1. Generate the evaluation function as usual
    expr = WrenCore.evaluation_fn_expr(keys(model.args), model.stmts)
    # 2. Instead of making an RGF, we directly `eval` it into the relevant module. This
    # will throw a world age error if we try to directly call `evaluation_fn(args...)`
    # because `evaluation_fn` only exists in a new world, but the *present function* (i.e.
    # `_reactant_evaluation_fn`) is still running in the old world. (This is the precise
    # issue that RGF works around)
    evaluation_fn = Core.eval(model.mod, expr)
    # 3. To fix that, we use Base.invokelatest which explicitly enters the newest world age
    # so that it can run `evaluation_fn`. In general, using invokelatest in Julia code is
    # slow. However, with Reactant this doesn't matter because we're only doing tracing
    # here. Once the MLIR is generated, the compiled code doesn't need to call invokelatest
    # again.
    return function (args...)
        return if Reactant.within_compile()
            Base.invokelatest(Reactant.call_with_reactant, evaluation_fn, args...)
        else
            # TODO(penelopeysm): Make this error friendlier.
            error(
                "Models converted for Reactant should only be evaluated inside Reactant's tracing context.",
            )
        end
    end
end

Reactant.@reactant_overlay function WrenCore._model_evaluation_fn(
    model::WrenCore.Model{A,C,F},
) where {A,C,F<:WrenCore.RuntimeGeneratedFunctions.RuntimeGeneratedFunction}
    # Reactant converts fields inside containers without calling to_rarray on each Model.
    # Rebuild their native evaluators when Reactant traces the model.
    return Reactant.call_with_native(_reactant_evaluation_fn, model)
end

# Model arguments should be constant data, with only parameters traced. However,
# untraced arrays make some matmuls very slow, so we convert all model arguments.
# https://github.com/EnzymeAD/Reactant.jl/issues/3167
# https://github.com/EnzymeAD/Reactant.jl/issues/3195
function _reactant_fields(fields::NamedTuple; kwargs...)
    # we call `to_rarray` on the aggregate NamedTuple rather than on each field individually
    # so that we preserve aliasing relationships between components of `fields`.
    data = map(x -> x isa WrenCore.Model ? nothing : x, fields)
    arrays = Reactant.to_rarray(WrenCore._dealias(data); kwargs...)
    return map(fields, arrays) do value, array
        value isa WrenCore.Model ? Reactant.to_rarray(value; kwargs...) : array
    end
end

const reactant_evaluation_lock = ReentrantLock()

"""
    Reactant.to_rarray(model::Model; kwargs...)

Convert a Wren model's arguments, conditioned values, and model-valued arguments for
Reactant. Accepts the same conversion keywords as `Reactant.to_rarray`.

Use `Reactant.@trace` explicitly for control flow that depends on traced values.
The converted model supports `simulate` directly and is also used by `VecModel`.
"""
function Reactant.to_rarray(model::WrenCore.Model; kwargs...)
    # Cache per model because Reactant freezes untracked arguments.
    evaluation_fn = lock(reactant_evaluation_lock) do
        cache = model._reactant_evaluation_fn
        isnothing(cache[]) && (cache[] = _reactant_evaluation_fn(model))
        return cache[]
    end
    return WrenCore.Model(
        model.name,
        _reactant_fields(model.args; kwargs...),
        model.stmts,
        model.mod;
        conditioned=_reactant_fields(model.conditioned; kwargs...),
        _unsafe_reuse_evaluation_fn=evaluation_fn,
        _unsafe_skip_dealias=true,
    )
end
