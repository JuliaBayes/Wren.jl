using ADTypes: ADTypes
import DifferentiationInterface as DI

"""
    _eval_context(adtype)

The [`EvalContext`](@ref) that a `VecModel` with the given AD backend should evaluate its
model with. Only Enzyme needs model arguments to be copied on evaluation (see [the
docs](@ref enzyme-copyargs)); other AD backends can track gradients through writes into
model arguments, so the copies can be skipped.
"""
_eval_context(::DI.AbstractADType) = EvalContext{false}()
_eval_context(::DI.AutoEnzyme) = EvalContext{true}()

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

# Most AD backends can directly take multiple arguments, which can often be slightly
# better for performance than using the closure
#
# TODO: handle Enzyme RTA and reduce_copies.
struct DILpAndGradPrep{A<:DI.AbstractADType,P,E}
    adtype::A
    prep::P
    eval_context::E
end
function prep_lp_and_grad(
    model::Model,
    adtype::DI.AbstractADType,
    reduce_copies::Bool,
    sample::AbstractVector,
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    accs::AccumulatorTuple,
)
    # TODO: reduce_copies
    eval_context = _eval_context(adtype)
    prep = DI.prepare_gradient(
        vectorised_lp,
        adtype,
        sample,
        DI.Constant(model),
        DI.Constant(lp_function),
        DI.Constant(parameter_space),
        DI.Constant(vecinfo),
        DI.Constant(accs),
        DI.Constant(eval_context),
    )
    return DILpAndGradPrep(adtype, prep, eval_context)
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
        DI.Constant(lp_and_grad_prep.eval_context),
    )
end

# Compiled ReverseDiff mandates that we use a closure, otherwise DI will not reuse the prep
# for it, meaning that each invocation of the gradient will recompile the tape.
struct LpAndGradClosure{M,E,L,P,V,A}
    model::M
    eval_context::E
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
    l.eval_context,
)
struct DILpAndGradPrepClosure{C<:LpAndGradClosure,A<:DI.AbstractADType,P}
    closure::C
    adtype::A
    prep::P
end
function prep_lp_and_grad(
    model::Model,
    adtype::DI.AutoReverseDiff{true},
    ::Bool, # reduce_copies - irrelevant for ReverseDiff
    sample::AbstractVector,
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    accs::AccumulatorTuple,
)
    # Most AD backends can directly take multiple arguments, which can often be slightly
    # better for performance than using the closure
    closure = LpAndGradClosure(
        model,
        _eval_context(adtype),
        lp_function,
        parameter_space,
        vecinfo,
        accs,
    )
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
