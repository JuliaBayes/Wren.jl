module WrenOpt

using LinearAlgebra:
    Adjoint,
    Diagonal,
    eigen,
    Transpose,
    qr!,
    cholesky,
    cholesky!,
    ldiv!,
    mul!,
    Symmetric,
    I,
    issuccess,
    UpperTriangular,
    diag,
    rank,
    svd,
    svdvals,
    norm,
    dot
using WrenCore: WrenCore, Model, logdensityof
using SparseArrays: SparseMatrixCSC, findnz, sparse
using StaticArrays: SMatrix, SVector
using Statistics: mean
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
import Plaice

export optimize_model, posterior, posterior_draws, marginalize

include("analysis.jl")
include("coordinates.jl")
include("transitions.jl")
include("statistics.jl")
include("regression.jl")
include("designs.jl")
include("series.jl")
include("factors.jl")
include("predictors.jl")
include("glm.jl")
include("log_scales.jl")
include("simplify.jl")
include("fixed_rows.jl")
include("rewrite.jl")

# Keep the ordinary observation for accumulators that need individual sites.
struct Rewrite <: AbstractWrenExpr
    original::AbstractWrenExpr
    reduced::AbstractWrenExpr
    guard::Union{Bool,Expr}
    captures::Tuple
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
    return Rewrite(original, reduced, guard, captures)
end

WrenCore.Expressions._wren_expr_to_display_expr(r::Rewrite) = syntax(r.original)

# A parent rechecks argument copies for Enzyme. It can replace the child's
# observations, so the original site still determines which arguments it reads.
WrenCore.parse_variables!(r::Rewrite, state::WrenCore.DataflowAnalysisState) =
    WrenCore.parse_variables!(r.original, state)

const StandardAccumulator = Union{
    WrenCore.LogPriorAccumulator,
    WrenCore.LogLikelihoodAccumulator,
    WrenCore.LogJacobianAccumulator,
    WrenCore.TrackedQuantityAccumulator,
    WrenCore.VNTAccumulator{:Params,false,WrenCore.GetParams},
}

@inline function use_reduction(accs)
    return WrenCore.hasacc(accs, Val(:LogLikelihood)) &&
           values(accs.nt) isa Tuple{Vararg{StandardAccumulator}}
end

function WrenCore.emit_model_expr(r::Rewrite, accs, conditioned, source, space, ctx)
    stmt = r.reduced
    active = :($(use_reduction)($accs))
    if stmt isa Sample && isexpr(stmt.rhs, :call) && first(stmt.rhs.args) === GroupNormal
        # A caller can supply a sampler vector even when requesting original
        # values. All readers must use the same map in both directions.
        active = true
        rhs = Expr(:call, stmt.rhs.args..., :($score_only($accs)))
        stmt = WrenCore._with_rhs(stmt, rhs)
    elseif stmt isa Union{DeferredEffects,JointEffects,CountBlock,CenteredPredictor} || (
        stmt isa Sample &&
        isexpr(stmt.rhs, :call) &&
        first(stmt.rhs.args) in (RotatedNormal, Coefficient, WhitenedSlopes, CountEffects)
    )
        active = true
    elseif stmt isa Sample &&
           isexpr(stmt.rhs, :call) &&
           first(stmt.rhs.args) in (SimplexColumns, StudentVector)
        active = :(
            $score_only($accs) &&
            $source isa $(WrenCore.FromVector{Vector{Float64}}) &&
            $space isa $(WrenCore.UnconstrainedSpace)
        )
    elseif stmt isa NormalLoop || (
        stmt isa Sample && isexpr(stmt.rhs, :call) && first(stmt.rhs.args) === Innovation
    )
        # A vector input or output needs the coordinate map. Model-space
        # evaluations can keep the original scalar distributions.
        active = :(
            $source isa $(WrenCore.FromVector) || $space isa $(WrenCore.UnconstrainedSpace)
        )
    elseif r.original isa TrackedQuantity && isexpr(stmt, :(=))
        # A tracked effect can be lazy only while its sole reader scores it.
        active = :($score_only($accs))
    elseif isexpr(stmt, :for)
        # A custom source can keep a distribution for later. Give it the
        # original vector of probabilities instead of a view of live counts.
        active = :(
            $active &&
            $source isa
            $(Union{WrenCore.FromPrior,WrenCore.FromValues,WrenCore.FromVector})
        )
    end
    reduced = WrenCore.emit_model_expr(stmt, accs, conditioned, source, space, ctx)
    original = WrenCore.emit_model_expr(r.original, accs, conditioned, source, space, ctx)
    if !isempty(r.captures)
        bindings = Expr(:block, (:($x = $x) for x in r.captures)...)
        original = Expr(:let, bindings, original)
    end
    return quote
        if $active && $(r.guard)
            $reduced
        else
            $original
        end
    end
end

include("evaluator.jl")
include("trace.jl")
include("conjugacy.jl")
include("linear.jl")
include("matching.jl")
include("lines.jl")
include("inference.jl")
include("draws.jl")
include("group_draws.jl")
include("county_draws.jl")
include("contrast_draws.jl")
include("parent_draws.jl")
include("glm_draws.jl")
include("laplace_draws.jl")
include("poisson_draws.jl")
include("binomial_draws.jl")
include("capture_draws.jl")
include("arma_draws.jl")
include("gp_draws.jl")
include("mixtures.jl")
include("word_mixture.jl")
include("profiles.jl")
include("mixture_draws.jl")
include("wide.jl")
include("panels.jl")

original_statements(model) = first(WrenCore._conditioning_code(model)).stmts

"""
    WrenOpt.explain(model)

List the original statements rewritten by WrenOpt and those blocked by
unknown dependencies. A safe statement with no matching rule appears in
neither list. Pass an optimized model to inspect its current mode.
"""
function explain(model::Model)
    fast = model.evaluation_fn.rgf isa PreparedEvaluator ? model : optimize_model(model)
    original = original_statements(model)
    parts = independent_statements(model, original)
    rewritten, blocked = Any[], Any[]
    for (i, stmt) in pairs(WrenCore._model_stmts(fast))
        stmt isa LineNumberNode && continue
        if stmt isa Rewrite
            push!(rewritten, syntax(original[i]))
        elseif parts === nothing || parts.blocked[i]
            push!(blocked, syntax(original[i]))
        end
    end
    return (; rewritten, blocked)
end

"""
    optimize_model(model::Model; aggressive=false, threaded=true) -> Model

Specialize a Wren model for repeated log density and gradient evaluation.
Precompute sufficient statistics, combine observations with a shared probability,
simplify residual sums and Gaussian regressions, and remove redundant calculations.
Return the input unchanged when no rule applies. With multiple Julia threads,
prepare large independent summaries in parallel. Use `threaded=false` for
serial preparation. Evaluation of the resulting model is the same either way.

Set `aggressive=true` for posterior inference. This permits dropping fixed
likelihood terms, reordering arithmetic and noncentering Normal effects
and random walks. Named draws keep their original units. Sampler coordinates, scores
and gradients can change. Convert points between models through `parameters`
and `vector_parameters`. Call `optimize_model` again with the default to
restore the full score and original coordinates. Use the default for
model comparison and evidence.

Call this after conditioning. The optimized model owns a snapshot of the data.
Treat these data as read-only. Changing the conditioning selects the original
statements. Call `optimize_model` again to specialize for the new observations.
Reductions change floating-point summation order.
"""
function optimize_model(model::Model; aggressive::Bool=false, threaded::Bool=true)
    previous = model.evaluation_fn.rgf
    existing = previous isa PreparedEvaluator
    existing && previous.aggressive == aggressive && return model
    code = WrenCore._conditioning_code(model)
    original = first(code).stmts
    profile=profile_terms(model, original; aggressive)
    special=profile===nothing ? rewrite_wide(model, original; aggressive) :
            (profile.scope, rewrite_profile(profile, original))
    args=model.args
    if special!==nothing
        scope, stmts=special
    elseif (scope=analyze(model.mod, args, model.conditioned, original; aggressive)) ===
           nothing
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
        args = trace_blocked!(stmts, scope, original, parts)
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
        return existing ? rebuild(model, scope, original; evaluator=last(code)) : model
    end
    (; evaluate, data) = prepare_evaluator(model, original, stmts, scope)
    evaluator = WrenCore.EvaluationFn(PreparedEvaluator(evaluate, data, code, aggressive))
    return rebuild(model, scope, stmts; evaluator, args)
end

function rebuild(model::Model, scope, stmts; evaluator=nothing, args=model.args)
    return Model(
        model.name,
        args,
        WrenStmts(stmts),
        model.mod;
        conditioned=scope.conditioned,
        enzyme_copy_argnames=model.enzyme_copy_argnames,
        _unsafe_reuse_evaluation_fn=evaluator,
    )
end

end # module WrenOpt
