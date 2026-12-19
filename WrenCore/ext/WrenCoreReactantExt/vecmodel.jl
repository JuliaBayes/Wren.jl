"""
    ReactantPrep

Stores the Reactant-compiled functions.
"""
struct ReactantPrep{P,G}
    primal::P
    value_and_gradient::G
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
function WrenCore.VecModel(
    model::WrenCore.Model,
    adtype::AutoReactant;
    latent_source::WrenCore.AbstractLatentSource=WrenCore.FromPrior(),
    lp_function=WrenCore.logjoint_transformed,
    parameter_space::WrenCore.AbstractParameterSpace=WrenCore.UnconstrainedSpace(),
    # Reactant doesn't use `WrenCore.reduce_copies`, but we still need this kwarg
    # to avoid a MethodError
    reduce_copies::Bool=true,
)
    vecinfo, sample = WrenCore._prepare_vecmodel_info(model, latent_source, parameter_space)
    # Model arguments should be constant data, with only parameters traced. However,
    # untraced arrays make some matmuls very slow, so we convert all model arguments.
    # https://github.com/EnzymeAD/Reactant.jl/issues/3167
    # https://github.com/EnzymeAD/Reactant.jl/issues/3195
    # Args and conditioned values are converted in one call so that aliasing relationships
    # between them are preserved.
    args, conditioned = Reactant.to_rarray((model.args, model.conditioned))
    # `_VecModelLP` calls the evaluation function directly rather than through
    # `_model_evaluation_fn`, so the overlay in simulate.jl doesn't apply; we have to
    # provide the Reactant evaluator ourselves.
    evaluation_fn = _reactant_evaluation_fn(model)

    accs = WrenCore.AccumulatorTuple(
        WrenCore.LogPriorAccumulator(),
        WrenCore.LogJacobianAccumulator(),
        WrenCore.LogLikelihoodAccumulator(),
    )

    lp_func = WrenCore._VecModelLP(
        evaluation_fn,
        args,
        conditioned,
        model.enzyme_copy_argnames,
        # TODO(penelopeysm): We'll conservatively copy the model args here just like we do
        # with Enzyme. However, I'm unsure if Enzyme-MLIR requires it.
        WrenCore.EvalContext{true}(),
        lp_function,
        parameter_space,
        vecinfo,
        accs,
    )

    reactant_sample = Reactant.to_rarray(sample)
    value_and_gradient_at = ValueAndGradientCallable(lp_func, adtype)
    compiled_lp = Reactant.@compile lp_func(reactant_sample)
    compiled_value_and_gradient = Reactant.@compile value_and_gradient_at(reactant_sample)
    adprep = ReactantPrep(compiled_lp, compiled_value_and_gradient)

    return WrenCore.VecModel(
        model,
        adtype,
        lp_function,
        parameter_space,
        vecinfo,
        accs,
        length(sample),
        lp_func,
        adprep,
        sample,
    )
end

const ReactantWrenModel = WrenCore.VecModel{M,A} where {M<:WrenCore.Model,A<:AutoReactant}
_to_host(x::Reactant.ConcreteRNumber{T}) where {T} = T(x)
function WrenCore.lp(vecmodel::ReactantWrenModel, params::AbstractVector)
    prepared_params = Reactant.to_rarray(convert(typeof(vecmodel.sample), params))
    return _to_host(vecmodel.adprep.primal(prepared_params))
end
function WrenCore.lp_and_grad(vecmodel::ReactantWrenModel, params::AbstractVector)
    prepared_params = Reactant.to_rarray(convert(typeof(vecmodel.sample), params))
    value, grad = vecmodel.adprep.value_and_gradient(prepared_params)
    return _to_host(value), Array(grad)
end
function WrenCore.lp_and_grad!(
    grad::AbstractVector,
    vecmodel::ReactantWrenModel,
    params::AbstractVector,
)
    length(grad) == vecmodel.dimension || throw(
        DimensionMismatch(
            "VecModel expects a gradient buffer of length $(vecmodel.dimension), but " *
            "received one of length $(length(grad)).",
        ),
    )
    value, allocating_grad = WrenCore.lp_and_grad(vecmodel, params)
    copyto!(grad, allocating_grad)
    return value, grad
end
