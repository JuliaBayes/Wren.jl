# Wren builds one evaluator per model definition. Keep the same separation
# between code and data for rewrites. The native evaluator takes the current
# summaries as one extra argument. Wren's public arguments and the statements
# used for Reactant tracing still contain exactly the original bindings.
const SUMMARY_ARG = gensym(:summaries)

struct PreparedEvaluator{F,T,O}
    evaluate::F
    data::T
    original::O
    aggressive::Bool
end

# A marginal or conditional is a new model. Its statements remain the
# source of truth when it is conditioned or optimized again.
struct InferenceEvaluator{F,T}
    evaluate::F
    data::T
end

# Chain and device copies still represent the same observations. Only a
# conditioning operation needs the code from before we summarized them.
function WrenCore._conditioning_code(
    model::Model{<:NamedTuple,<:NamedTuple,<:WrenCore.EvaluationFn{<:PreparedEvaluator}},
)
    return model.evaluation_fn.rgf.original
end

@inline function (f::Union{PreparedEvaluator,InferenceEvaluator})(
    source,
    space,
    accs,
    args,
    conditioned,
    copies,
    ctx,
)
    inputs = merge(args, NamedTuple{(SUMMARY_ARG,)}((f.data,)))
    return f.evaluate(source, space, accs, inputs, conditioned, copies, ctx)
end

function slot!(data, x)
    push!(data, x)
    return :($(getfield)($SUMMARY_ARG, $(length(data))))
end

template!(data, x) = x
template!(data, x::QuoteNode) = x.value isa Symbol ? x : slot!(data, x.value)
template!(data, x::Expr) = Expr(x.head, map(a -> template!(data, a), x.args)...)
template!(data, x::WrenExpr) = WrenExpr(x.head, map(a -> template!(data, a), x.args))
template!(data, x::AddLogLikelihood) = AddLogLikelihood(x.name, template!(data, x.expr))
template!(data, x::ReturnStatement) = ReturnStatement(template!(data, x.expr))
template!(data, x::OtherStatement) = OtherStatement(template!(data, x.expr))
template!(data, x::Union{Sample,Observe}) = WrenCore._with_rhs(x, template!(data, x.rhs))
template!(data, x::IID) = IID(template!(data, x.tilde), template!(data, x.size))
function template!(data, x::TrackedQuantity)
    return TrackedQuantity(
        x.name,
        template!(data, x.expr),
        x.always_evaluated,
        x.tqs_triggering_evaluation,
    )
end
template!(data, p::JointEffects) = JointEffects(template!(data, p.effects), p.scale)
function template!(data, p::CountBlock)
    return CountBlock(
        template!(data, p.ordinary),
        p.effects,
        p.scale,
        template!(data, p.kernel),
    )
end
function template!(data, r::Rewrite)
    return Rewrite(
        r.original,
        template!(data, r.reduced),
        template!(data, r.guard),
        r.captures,
    )
end

# Match literals by identity. In particular 1 and 1.0 require different code.
# This visits the generated syntax. It never compares data arrays.
# Unrecognized statement forms can only match the very same statement.
function same_code(a, b)
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa Union{Expr,WrenExpr}
        return a.head === b.head && same_statements(a.args, b.args)
    elseif a isa Union{
        Rewrite,
        JointEffects,
        CenteredPredictor,
        CountBlock,
        AddLogLikelihood,
        OtherStatement,
        ReturnStatement,
        TrackedQuantity,
        IID,
        Observe,
        Sample,
    }
        return all(i -> same_code(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
    end
    return false
end

function same_statements(a, b)
    return length(a) == length(b) && all(i -> same_code(a[i], b[i]), eachindex(a))
end

# Each @wren definition owns its original statement vector. Keep its last
# template in each mode so switching modes does not evict the other one.
# Neither the key nor the generated code needs the model's data.
struct EvaluatorTemplate
    mod::Module
    names::Tuple
    code::Vector
    evaluate::WrenCore.EvaluationFn
end

struct EvaluatorCache
    lock::ReentrantLock
    modes::Dict{Symbol,EvaluatorTemplate}
end
const TEMPLATES = WeakKeyDict{Vector,EvaluatorCache}()

function prepare_evaluator(model, original, stmts, scope::Scope)
    mode = scope.aggressive ? :aggressive : :default
    return prepare_evaluator(model, original, stmts, mode)
end

function prepare_evaluator(model, original, stmts, mode::Symbol)
    data = Any[]
    code = copy(stmts)
    for (i, stmt) in pairs(code)
        if stmt isa Rewrite || mode in (:marginal, :conditional, :posterior)
            code[i] = template!(data, stmt)
        end
    end
    names = (keys(model.args)..., SUMMARY_ARG)
    # Only callers preparing the same definition need to wait for code generation.
    cache = get!(TEMPLATES, original) do
        EvaluatorCache(ReentrantLock(), Dict{Symbol,EvaluatorTemplate}())
    end
    evaluate = Base.@lock cache.lock begin
        last = get(cache.modes, mode, nothing)
        if last === nothing ||
           last.mod !== model.mod ||
           last.names !== names ||
           !same_statements(last.code, code)
            fn = WrenCore.make_evaluation_fn(names, code, model.mod)
            last = EvaluatorTemplate(model.mod, names, code, fn)
            cache.modes[mode] = last
        end
        last.evaluate
    end
    return (; evaluate, data=Tuple(data))
end

function inference_model(model, scope, stmts, mode)
    original = original_statements(model)
    (; evaluate, data) = prepare_evaluator(model, original, stmts, mode)
    evaluator = WrenCore.EvaluationFn(InferenceEvaluator(evaluate, data))
    return rebuild(model, scope, stmts; evaluator)
end
