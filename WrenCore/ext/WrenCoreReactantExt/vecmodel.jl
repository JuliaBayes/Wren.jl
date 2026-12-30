# Model arguments should be constant data, with only parameters traced. However,
# untraced arrays make some matmuls very slow, so we convert all model arguments.
# https://github.com/EnzymeAD/Reactant.jl/issues/3167
# https://github.com/EnzymeAD/Reactant.jl/issues/3195
#
# Args and conditioned values are converted in one call so that aliasing relationships
# between them are preserved.
#
# Note that `lp` and `lp_and_grad` are prepared separately, so if both of them use Reactant
# there will be two converted copies of the model's data.
_convert_model(model::WrenCore.Model) = Reactant.to_rarray(model)

# Unlike with plain Enzyme, we don't need to copy the model args to get correct gradients
# when latents are written into them.
# https://github.com/JuliaBayes/Wren.jl/issues/449
const EVAL_CONTEXT = WrenCore.EvalContext{false}()

_to_host(x::Reactant.ConcreteRNumber{T}) where {T} = T(x)

struct ReactantLpPrep{F,M<:WrenCore.Model,X<:AbstractVector}
    compiled::F
    model::M
    sample::X
end
function WrenCore.prep_lp(
    model::WrenCore.Model,
    ::WrenCore.WithReactant{Nothing},
    sample::AbstractVector,
    lp_function::Any,
    parameter_space::WrenCore.AbstractParameterSpace,
    vecinfo::WrenCore.VecInfo,
    accs::WrenCore.AccumulatorTuple,
)
    reactant_model = _convert_model(model)
    reactant_sample = Reactant.to_rarray(sample)
    compiled = Reactant.@compile WrenCore.vectorised_lp(
        reactant_sample,
        reactant_model,
        lp_function,
        parameter_space,
        vecinfo,
        accs,
        EVAL_CONTEXT,
    )
    return ReactantLpPrep(compiled, reactant_model, sample)
end
function WrenCore.impl_lp(
    x::AbstractVector,
    lp_prep::ReactantLpPrep,
    ::WrenCore.Model, # use the converted model in the prep instead
    lp_function::Any,
    parameter_space::WrenCore.AbstractParameterSpace,
    vecinfo::WrenCore.VecInfo,
    accs::WrenCore.AccumulatorTuple,
)
    # The compiled function only accepts the array type that it was compiled with.
    reactant_x = Reactant.to_rarray(convert(typeof(lp_prep.sample), x))
    value = lp_prep.compiled(
        reactant_x,
        lp_prep.model,
        lp_function,
        parameter_space,
        vecinfo,
        accs,
        EVAL_CONTEXT,
    )
    return _to_host(value)
end

_with_primal(::AutoEnzyme{Nothing}) = Enzyme.ReverseWithPrimal
_with_primal(adtype::AutoEnzyme) = Enzyme.WithPrimal(adtype.mode)
_with_primal(x) = error("unreachable: AutoReactant containing non-AutoEnzyme AD type: $x")

function _value_and_gradient(adtype::AutoReactant, x, args...)
    result = Enzyme.gradient(
        _with_primal(adtype.mode),
        WrenCore.vectorised_lp,
        x,
        map(Enzyme.Const, args)...,
    )
    return result.val, first(result.derivs)
end

struct ReactantLpAndGradPrep{A<:AutoReactant,F,M<:WrenCore.Model}
    adtype::A
    compiled::F
    model::M
end
WrenCore.lp_and_grad_adtype(prep::ReactantLpAndGradPrep) = prep.adtype
function WrenCore.prep_lp_and_grad(
    model::WrenCore.Model,
    adtype::AutoReactant,
    ::Bool, # reduce_copies
    sample::AbstractVector,
    lp_function::Any,
    parameter_space::WrenCore.AbstractParameterSpace,
    vecinfo::WrenCore.VecInfo,
    accs::WrenCore.AccumulatorTuple,
)
    reactant_model = _convert_model(model)
    reactant_sample = Reactant.to_rarray(sample)
    compiled = Reactant.@compile _value_and_gradient(
        adtype,
        reactant_sample,
        reactant_model,
        lp_function,
        parameter_space,
        vecinfo,
        accs,
        EVAL_CONTEXT,
    )
    return ReactantLpAndGradPrep(adtype, compiled, reactant_model)
end
function WrenCore.impl_lp_and_grad(
    x::AbstractVector,
    lp_and_grad_prep::ReactantLpAndGradPrep,
    ::WrenCore.Model, # use the converted model in the prep instead
    lp_function::Any,
    parameter_space::WrenCore.AbstractParameterSpace,
    vecinfo::WrenCore.VecInfo,
    accs::WrenCore.AccumulatorTuple,
)
    value, grad = lp_and_grad_prep.compiled(
        lp_and_grad_prep.adtype,
        Reactant.to_rarray(x),
        lp_and_grad_prep.model,
        lp_function,
        parameter_space,
        vecinfo,
        accs,
        EVAL_CONTEXT,
    )
    return _to_host(value), Array(grad)
end
