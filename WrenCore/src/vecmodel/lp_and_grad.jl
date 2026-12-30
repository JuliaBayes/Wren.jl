using ADTypes: ADTypes
import DifferentiationInterface as DI

# The AD backend that `lp_and_grad` was prepared with.
#
# Silent fallback, but it's only used for printing so not a massive problem
lp_and_grad_adtype(::Any) = nothing
lp_and_grad_adtype(::Nothing) = nothing

function prep_lp_and_grad(
    ::Model,
    ::Union{Nothing,ADTypes.NoAutoDiff},
    ::Bool,
    ::AbstractVector,
    ::Any,
    ::AbstractParameterSpace,
    ::VecInfo,
    ::AccumulatorTuple,
)
    return nothing
end
function impl_lp_and_grad(
    ::AbstractVector, # x
    ::Nothing, # lp_and_grad_prep
    ::Model, # model
    ::Any, # lp_function
    ::AbstractParameterSpace, # parameter_space
    ::VecInfo, # vecinfo
    ::AccumulatorTuple, # accs
)
    # TODO: make a nicer error
    error("gradients not prepared on this VecModel")
end
# Fallback for preps that can't write into `grad` directly (e.g. Reactant). This also means
# that we get the error above if gradients weren't prepared.
function impl_lp_and_grad!(
    grad::AbstractVector,
    x::AbstractVector,
    lp_and_grad_prep,
    args...,
)
    lp, new_grad = impl_lp_and_grad(x, lp_and_grad_prep, args...)
    copyto!(grad, new_grad)
    return lp, grad
end

# Most AD backends can directly take multiple arguments, which can often be slightly
# better for performance than using the closure
struct DILpAndGradPrep{A<:DI.AbstractADType,P}
    adtype::A
    prep::P
end
lp_and_grad_adtype(prep::DILpAndGradPrep) = prep.adtype
function prep_lp_and_grad(
    model::Model,
    adtype::DI.AbstractADType,
    ::Bool, # reduce_copies
    sample::AbstractVector,
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    accs::AccumulatorTuple,
)
    prep = DI.prepare_gradient(
        vectorised_lp,
        adtype,
        sample,
        DI.Constant(model),
        DI.Constant(lp_function),
        DI.Constant(parameter_space),
        DI.Constant(vecinfo),
        DI.Constant(accs),
        DI.Constant(EvalContext{false}()),
    )
    return DILpAndGradPrep(adtype, prep)
end
function impl_lp_and_grad(
    x::AbstractVector,
    lp_and_grad_prep::DILpAndGradPrep,
    model::Model,
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    accs::AccumulatorTuple,
)
    adtype = lp_and_grad_prep.adtype
    return DI.value_and_gradient(
        vectorised_lp,
        lp_and_grad_prep.prep,
        adtype,
        x,
        DI.Constant(model),
        DI.Constant(lp_function),
        DI.Constant(parameter_space),
        DI.Constant(vecinfo),
        DI.Constant(accs),
        DI.Constant(EvalContext{false}()),
    )
end
function impl_lp_and_grad!(
    grad::AbstractVector,
    x::AbstractVector,
    lp_and_grad_prep::DILpAndGradPrep,
    model::Model,
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    accs::AccumulatorTuple,
)
    adtype = lp_and_grad_prep.adtype
    return DI.value_and_gradient!(
        vectorised_lp,
        grad,
        lp_and_grad_prep.prep,
        adtype,
        x,
        DI.Constant(model),
        DI.Constant(lp_function),
        DI.Constant(parameter_space),
        DI.Constant(vecinfo),
        DI.Constant(accs),
        DI.Constant(EvalContext{false}()),
    )
end

# Compiled ReverseDiff mandates that we use a closure, otherwise DI will not reuse the prep
# for it, meaning that each invocation of the gradient will recompile the tape.
struct LpAndGradClosure{M,L,P,V,A}
    model::M
    lp_function::L
    parameter_space::P
    vecinfo::V
    accs::A
end
(l::LpAndGradClosure)(x) = vectorised_lp(
    x,
    l.model,
    l.lp_function,
    l.parameter_space,
    l.vecinfo,
    l.accs,
    EvalContext{false}(),
)
struct DILpAndGradPrepClosure{C<:LpAndGradClosure,A<:DI.AbstractADType,P}
    closure::C
    adtype::A
    prep::P
end
lp_and_grad_adtype(prep::DILpAndGradPrepClosure) = prep.adtype
function prep_lp_and_grad(
    model::Model,
    adtype::DI.AutoReverseDiff{true},
    ::Bool, # reduce_copies
    sample::AbstractVector,
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    accs::AccumulatorTuple,
)
    # Most AD backends can directly take multiple arguments, which can often be slightly
    # better for performance than using the closure
    closure = LpAndGradClosure(model, lp_function, parameter_space, vecinfo, accs)
    prep = DI.prepare_gradient(closure, adtype, sample)
    return DILpAndGradPrepClosure(closure, adtype, prep)
end
function impl_lp_and_grad(
    x::AbstractVector,
    lp_and_grad_prep::DILpAndGradPrepClosure,
    # all the arguments below are already captured in the closure. Since VecModel calls
    # `impl_lp_and_grad` with the same arguments each time, this should always be the same
    # as the ones stored in the closure; any difference is a programming error.
    ::Model,
    ::Any,
    ::AbstractParameterSpace,
    ::VecInfo,
    ::AccumulatorTuple,
)
    return DI.value_and_gradient(
        lp_and_grad_prep.closure,
        lp_and_grad_prep.prep,
        lp_and_grad_prep.adtype,
        x,
    )
end
function impl_lp_and_grad!(
    grad::AbstractVector,
    x::AbstractVector,
    lp_and_grad_prep::DILpAndGradPrepClosure,
    # all the arguments below are already captured in the closure. Since VecModel calls
    # `impl_lp_and_grad!` with the same arguments each time, this should always be the same
    # as the ones stored in the closure; any difference is a programming error.
    ::Model,
    ::Any,
    ::AbstractParameterSpace,
    ::VecInfo,
    ::AccumulatorTuple,
)
    return DI.value_and_gradient!(
        lp_and_grad_prep.closure,
        grad,
        lp_and_grad_prep.prep,
        lp_and_grad_prep.adtype,
        x,
    )
end
