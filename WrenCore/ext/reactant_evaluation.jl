
# Tensor indexing supports traced indices and keeps slices traceable inside branches.
# https://github.com/EnzymeAD/Reactant.jl/issues/3830
WrenCore._maybe_view(value::Reactant.TracedRArray, indices...) = value[indices...]

function _reactant_evaluation_fn(model::WrenCore.Model)
    expr = WrenCore.evaluation_fn_expr(keys(model.args), model.stmts)
    # Reactant cannot compile the opaque closures RGF creates for @trace.
    evaluate = Core.eval(model.mod, expr)
    # Conversion can define the evaluator inside the function that first calls it.
    # Enter Reactant's tracing interpreter in that world so @trace sees traced branches.
    return function (args...)
        if Reactant.within_compile()
            return Base.invokelatest(Reactant.call_with_reactant, evaluate, args...)
        end
        return Base.invokelatest(evaluate, args...)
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
    # Transfer data together so conditioned names can share a mutable value.
    data = map(x -> x isa WrenCore.Model ? nothing : x, fields)
    arrays = Reactant.to_rarray(WrenCore._dealias(data); kwargs...)
    return map(fields, arrays) do value, array
        value isa WrenCore.Model ? Reactant.to_rarray(value; kwargs...) : array
    end
end

const reactant_evaluation_lock = ReentrantLock()

"""
    Reactant.to_rarray(model::Model; kwargs...)

Convert a Wren model's arguments, conditioned values, and model-valued arguments for Reactant.
Accepts the same conversion keywords as `Reactant.to_rarray`.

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
