"""
    ReactantPrep(adtype, compiled)

Stores a Reactant-compiled function of the (device) parameter vector. This is used for both
`lp` and `lp_and_grad`.
"""
struct ReactantPrep{A<:AutoReactant,F}
    adtype::A
    compiled::F
end
struct ValueAndGradientCallable{F,A}
    f::F
    adtype::A
end

_with_primal(::AutoEnzyme{Nothing}) = Enzyme.ReverseWithPrimal
_with_primal(adtype::AutoEnzyme) = Enzyme.WithPrimal(adtype.mode)
_with_primal(x) = error("unreachable: AutoReactant containing non-AutoEnzyme AD type: $x")

function (f::ValueAndGradientCallable)(params)
    result = Enzyme.gradient(_with_primal(f.adtype.mode), f.f, params)
    return result.val, only(result.derivs)
end

# The log-density function that is compiled by Reactant.
function _reactant_lp_func(vm::WrenCore.VecModel)
    # Model arguments should be constant data, with only parameters traced. However,
    # untraced arrays make some matmuls very slow, so we convert all model arguments.
    # https://github.com/EnzymeAD/Reactant.jl/issues/3167
    # https://github.com/EnzymeAD/Reactant.jl/issues/3195
    # The whole model is converted in one call so that aliasing relationships between args
    # and conditioned values are preserved.
    reactant_model = Reactant.to_rarray(vm.model)
    return WrenCore._VecModelLP(
        reactant_model,
        # TODO(penelopeysm): We'll conservatively copy the model args here just like we do
        # with Enzyme. However, I'm unsure if Enzyme-MLIR requires it.
        WrenCore.EvalContext{true}(),
        vm.lp_function,
        vm.parameter_space,
        vm.vecinfo,
        vm.accs,
    )
end

function WrenCore._prepare_lp(adtype::AutoReactant, vm::WrenCore.VecModel)
    lp_func = _reactant_lp_func(vm)
    reactant_sample = Reactant.to_rarray(vm.sample)
    return ReactantPrep(adtype, Reactant.@compile lp_func(reactant_sample))
end
function WrenCore._prepare_lp_and_grad(adtype::AutoReactant, vm::WrenCore.VecModel)
    value_and_gradient_at = ValueAndGradientCallable(_reactant_lp_func(vm), adtype)
    reactant_sample = Reactant.to_rarray(vm.sample)
    return ReactantPrep(adtype, Reactant.@compile value_and_gradient_at(reactant_sample))
end

_to_host(x::Reactant.ConcreteRNumber{T}) where {T} = T(x)
function WrenCore._lp_impl(
    p::ReactantPrep,
    vecmodel::WrenCore.VecModel,
    params::AbstractVector,
)
    prepared_params = Reactant.to_rarray(convert(typeof(vecmodel.sample), params))
    return _to_host(p.compiled(prepared_params))
end
function WrenCore._lp_and_grad_impl(
    p::ReactantPrep,
    ::WrenCore.VecModel,
    params::AbstractVector,
)
    value, grad = p.compiled(Reactant.to_rarray(params))
    return _to_host(value), Array(grad)
end
function WrenCore._lp_and_grad_impl!(
    grad::AbstractVector,
    p::ReactantPrep,
    vecmodel::WrenCore.VecModel,
    params::AbstractVector,
)
    length(grad) == vecmodel.dimension || throw(
        DimensionMismatch(
            "VecModel expects a gradient buffer of length $(vecmodel.dimension), but " *
            "received one of length $(length(grad)).",
        ),
    )
    value, allocating_grad = WrenCore._lp_and_grad_impl(p, vecmodel, params)
    copyto!(grad, allocating_grad)
    return value, grad
end
