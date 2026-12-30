# This is the real implementation of calculating the vectorised logpdf - everything else
# flows through this.
function vectorised_lp(
    x::AbstractVector,
    model::Model,
    lp_function,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    accs::AccumulatorTuple,
    eval_context::EvalContext,
)
    source = FromVector(x, vecinfo)
    evaluation_fn = _model_evaluation_fn(model)
    _, accs = evaluation_fn(
        source,
        parameter_space,
        accs,
        model.args,
        model.conditioned,
        model.enzyme_copy_argnames,
        eval_context,
    )
    return lp_function(accs)
end

# The backend that `lp` was prepared with. Like `lp_and_grad_adtype`, this is only used for
# printing.
lp_backend(::Any) = nothing

function prep_lp(
    ::Model,
    ::Nothing,
    ::AbstractVector,
    ::Any,
    ::AbstractParameterSpace,
    ::VecInfo,
    ::AccumulatorTuple,
)
    return nothing
end

@inline function impl_lp(
    x::AbstractVector,
    ::Nothing, # lp_prep
    model::Model,
    lp_function,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    accs::AccumulatorTuple,
)
    return vectorised_lp(
        x,
        model,
        lp_function,
        parameter_space,
        vecinfo,
        accs,
        EvalContext{false}(),
    )
end
