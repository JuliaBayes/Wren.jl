module WrenOpt

using LinearAlgebra:
    qr!, cholesky, Symmetric, issuccess, UpperTriangular, diag, rank, svd, norm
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

export optimize_model, posterior, marginalize

include("analysis.jl")
include("statistics.jl")
include("regression.jl")
include("predictors.jl")
include("simplify.jl")
include("fixed_rows.jl")
include("rewrite.jl")

# Wren reuses model statements on reconditioning. Keep the ordinary observation
# for a new data set, deconditioning and accumulators that need individual sites.
struct Rewrite <: AbstractWrenExpr
    original::AbstractWrenExpr
    reduced::AbstractWrenExpr
    conditioned::Union{NamedTuple,Expr}
    guard::Union{Bool,Expr}
    captures::Tuple
    aggressive::Bool
end

function Rewrite(original, reduced, scope::Scope, guard=true)
    captures = ()
    if original isa Batch
        # A non-vectorizable batch builds distributions in a comprehension.
        # Capturing a sample assigned on multiple paths can box it even in
        # the reduced branch. Bind those values locally in the fallback.
        names = Set{Symbol}()
        for site in original.body.args
            site isa LineNumberNode && continue
            isexpr(site.rhs, :call) || continue
            # Directly indexed arguments do not need a comprehension.
            all(Iterators.drop(site.rhs.args, 1)) do arg
                !(arg isa Union{Expr,WrenExpr}) ||
                    indexed(arg, original.loop_idx) isa Symbol
            end && continue
            union!(names, WrenCore.get_used_symbols(site.rhs))
        end
        delete!(names, original.loop_idx)
        captures =
            Tuple(x for x in names if haskey(scope.samples, x) && scope.writes[x] == 1)
    end
    return Rewrite(original, reduced, scope.conditioned, guard, captures, scope.aggressive)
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
    snapshot = r.conditioned isa Expr ? r.conditioned : QuoteNode(r.conditioned)
    reduced = WrenCore.emit_model_expr(r.reduced, accs, conditioned, rest...)
    original = WrenCore.emit_model_expr(r.original, accs, conditioned, rest...)
    if !isempty(r.captures)
        bindings = Expr(:block, (:($x = $x) for x in r.captures)...)
        original = Expr(:let, bindings, original)
    end
    return quote
        if $(use_reduction)($accs) && $conditioned === $snapshot && $(r.guard)
            $reduced
        else
            $original
        end
    end
end

include("evaluator.jl")
include("conjugacy.jl")
include("linear.jl")
include("matching.jl")
include("lines.jl")
include("inference.jl")

function original_statements(model)
    stmts = WrenCore._model_stmts(model)
    any(s -> s isa Rewrite, stmts) || return stmts
    return WrenStmts([s isa Rewrite ? s.original : s for s in stmts]).stmts
end

"""
    optimize_model(model::Model; aggressive=false, threaded=true) -> Model

Specialize a Wren model for repeated log density and gradient evaluation.
Precompute sufficient statistics, combine observations with a shared probability,
simplify residual sums and Gaussian regressions, and remove redundant calculations.
Return the input unchanged when no rule applies. With multiple Julia threads,
prepare large independent summaries in parallel. Use `threaded=false` for
serial preparation. Evaluation of the resulting model is the same either way.

Set `aggressive=true` to preserve the target up to a parameter-independent
additive constant in log space. This permits dropping fixed terms and
reordering arithmetic in the likelihood. Use the default for absolute scores,
model comparison and evidence. Call `optimize_model` again with the default
to restore the full score.

Call this after conditioning. The optimized model owns a snapshot of the data.
Treat these data as read-only. Changing the conditioning selects the original
statements. Call `optimize_model` again to specialize for the new observations.
Reductions change floating-point summation order.
"""
function optimize_model(model::Model; aggressive::Bool=false, threaded::Bool=true)
    original = WrenCore._model_stmts(model)
    existing = findfirst(s -> s isa Rewrite, original)
    if existing !== nothing
        previous = original[existing]
        previous.conditioned === model.conditioned &&
            previous.aggressive == aggressive &&
            return model
        original = original_statements(model)
    end
    scope = analyze(model.mod, model.args, model.conditioned, original; aggressive)
    if scope === nothing
        parts = independent_statements(model, original)
        parts === nothing && return model
        scope = analyze(
            model.mod,
            model.args,
            model.conditioned,
            parts.safe;
            partial=true,
            aggressive,
            early_return=parts.early_return,
        )
        scope === nothing && return model
        stmts = rewrite(scope, parts.safe; threaded)
        stmts[parts.blocked] = original[parts.blocked]
    else
        stmts = rewrite(scope, original; threaded)
    end
    changed = false
    for i in eachindex(stmts)
        stmts[i] === original[i] && continue
        stmts[i] isa Rewrite || (stmts[i] = Rewrite(original[i], stmts[i], scope))
        changed = true
    end
    if !changed
        return existing === nothing ? model : rebuild(model, scope, original)
    end
    evaluator = prepare_evaluator(model, stmts, scope.conditioned)
    return rebuild(model, scope, stmts; evaluator)
end

function rebuild(model::Model, scope, stmts; evaluator=nothing)
    return Model(
        model.name,
        model.args,
        WrenStmts(stmts),
        model.mod;
        conditioned=scope.conditioned,
        enzyme_copy_argnames=model.enzyme_copy_argnames,
        _unsafe_reuse_evaluation_fn=evaluator,
    )
end

end # module WrenOpt
