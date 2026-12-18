# https://github.com/EnzymeAD/Reactant.jl/issues/3830
WrenCore._maybe_view(value::Reactant.TracedRArray, indices...) = value[indices...]

# For Reactant, we can't use RGF because `Reactant.@trace` inside a model expands to a
# closure. RGF then converts the closure into an OpaqueClosure which Reactant can't see
# inside. This necessitates the present code where we:
function _reactant_evaluation_fn(model::WrenCore.Model)
    # 1. Generate the evaluation function as usual
    expr = WrenCore.evaluation_fn_expr(keys(model.args), WrenCore._model_stmts(model))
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
    #
    # There's an extra subtlety here in that we need to call
    # `invokelatest(call_with_reactant, ...)` rather than just `invokelatest(evaluation_fn,
    # ...)`. This is apparently because during Reactant compilation, it deliberately leaves
    # Julia intrinsics alone, of which invokelatest is one. To make sure that we actually do
    # trace `evaluation_fn`, we need to force Reactant to compile it using
    # `call_with_reactant` (but also in the newest world, hence `invokelatest`).
    return function (args...)
        Base.invokelatest(Reactant.call_with_reactant, evaluation_fn, args...)
    end
end

# Under tracing, whenever we try to access the model's evaluation function, replace it with
# the Reactant-traced version of it.
#
# NOTE: This mandates that, for any context where we want to use Reactant to trace a model's
# evaluation function, we MUST obtain the evaluation function via the accessor function
# `_model_evaluation_fn(model)` rather than directly accessing the field, as the latter
# won't be intercepted.
Reactant.@reactant_overlay function WrenCore._model_evaluation_fn(
    model::WrenCore.Model{A,C,F},
) where {A,C,F<:WrenCore.EvaluationFn}
    return Reactant.call_with_native(_reactant_evaluation_fn, model)
end

# When we call `to_rarray(model)`, Reactant will walk the fields of the model and convert
# them one by one. Sometimes, converting an RGF can lead to errors (e.g. if it contains an
# OpaqueClosure, but possibly also other scenarios). Furthermore, we don't actually need to
# convert the RGF because it's completely sidestepped during tracing (see above)!
#
# These overloads tell Reactant to just ignore the RGF, passing it through unchanged.
#
# These overloads are also why we need to wrap the RGF in the EvaluationFn wrapper. Firstly,
# without it, we would be committing type piracy on RGF + Reactant. Secondly, semantically
# it doesn't seem obvious to me that *no* RGFs should ever be converted with `to_rarray`; we
# only know that we can skip conversion here precisely because we don't ever use the RGF
# under tracing. That seems like an invariant that WrenCore should provide, not RGF.
#
# I confess to not understanding the exact implementation here, but it's taken taken from
# LuxCoreReactantExt, so there is some prior art. See
#
# https://github.com/LuxDL/Lux.jl/blob/3aba1879c9333e07a68a95878bf628f3384eb9c1/lib/LuxCore/ext/ReactantExt.jl
#
# The same applies to the model's statements (`WrenStmts`): they are the model's code, not
# data, and are only used to build the evaluation function. Without this, e.g.
# `to_rarray(model; track_numbers=Number)` tries to convert the line numbers inside
# `LineNumberNode`s, which fails.
#
# In `TracedToTypes` mode, Reactant builds the key for its cache of traced calls, so we add
# the object itself to the key (as in https://github.com/LuxDL/Lux.jl/pull/1799). Otherwise,
# two calls that differ only in these objects could share one cached call.
const NotTraced = Union{WrenCore.EvaluationFn,WrenCore.WrenStmts}
function Reactant.traced_type_inner(
    @nospecialize(T::Type{<:NotTraced}),
    seen,
    @nospecialize(mode::Reactant.TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime),
)
    return T
end
function Reactant.make_tracer(
    seen,
    @nospecialize(prev::NotTraced),
    @nospecialize(path),
    mode;
    kwargs...,
)
    if mode == Reactant.TracedToTypes
        push!(path, prev)
        return nothing
    end
    return prev
end
