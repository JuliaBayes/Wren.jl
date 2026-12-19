module WrenOpt

using LinearAlgebra: qr!, cholesky, Symmetric, issuccess
using WrenCore: WrenCore, Model, logdensityof
using WrenCore.Expressions:
    AbstractWrenExpr,
    AddLogLikelihood,
    Batch,
    IID,
    Observe,
    OtherStatement,
    ReturnStatement,
    Sample,
    TrackedQuantity,
    WrenExpr,
    WrenStmts
import WrenDists as WD

export optimize_model

include("analysis.jl")
include("statistics.jl")
include("regression.jl")
include("predictors.jl")
include("simplify.jl")
include("rewrite.jl")

# Wren reuses model statements on reconditioning. Keep the ordinary observation
# for a new data set, deconditioning and accumulators that need individual sites.
struct Rewrite <: AbstractWrenExpr
    original::AbstractWrenExpr
    reduced::AbstractWrenExpr
    conditioned::NamedTuple
    guard::Union{Bool,Expr}
end
WrenCore.Expressions._wren_expr_to_display_expr(r::Rewrite) = syntax(r.original)

const StandardAccumulator = Union{
    WrenCore.LogPriorAccumulator,
    WrenCore.LogLikelihoodAccumulator,
    WrenCore.LogJacobianAccumulator,
    WrenCore.TrackedQuantityAccumulator,
    WrenCore.VNTAccumulator,
}

@inline function use_reduction(accs)
    return WrenCore.hasacc(accs, Val(:LogLikelihood)) &&
           values(accs.nt) isa Tuple{Vararg{StandardAccumulator}}
end

function WrenCore.emit_model_expr(r::Rewrite, accs, conditioned, rest...)
    reduced = WrenCore.emit_model_expr(r.reduced, accs, conditioned, rest...)
    original = WrenCore.emit_model_expr(r.original, accs, conditioned, rest...)
    return quote
        if $(use_reduction)($accs) &&
           $conditioned === $(QuoteNode(r.conditioned)) &&
           $(r.guard)
            $reduced
        else
            $original
        end
    end
end

"""
    optimize_model(model::Model) -> Model

Specialize a Wren model for repeated log density and gradient evaluation.
Precompute sufficient statistics, simplify residual sums and Gaussian
regressions, and remove redundant calculations. Return the input unchanged
when no rule applies.

Call this after conditioning. The optimized model owns a snapshot of the data.
Treat these data as read-only. Changing the conditioning selects the original
statements. Call `optimize_model` again to specialize for the new observations.
Reductions change floating-point summation order.
"""
function optimize_model(model::Model)
    original = WrenCore._model_stmts(model)
    i = findfirst(s -> s isa Rewrite, original)
    if i !== nothing
        original[i].conditioned === model.conditioned && return model
        original = WrenStmts([s isa Rewrite ? s.original : s for s in original]).stmts
    end
    scope = analyze(model.mod, model.args, model.conditioned, original)
    scope === nothing && return model
    stmts = rewrite(scope, original)
    changed = false
    for i in eachindex(stmts)
        if stmts[i] !== original[i]
            if !(stmts[i] isa Rewrite)
                stmts[i] = Rewrite(original[i], stmts[i], scope.conditioned, true)
            end
            changed = true
        end
    end
    changed || return model
    return Model(
        model.name,
        model.args,
        WrenStmts(stmts),
        model.mod;
        conditioned=scope.conditioned,
        enzyme_copy_argnames=model.enzyme_copy_argnames,
    )
end

end # module WrenOpt
