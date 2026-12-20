# Inspect only the density at an otherwise opaque call. Its observations
# must be independent of other blocked statements that could change them.
function trace_blocked!(stmts, scope, original, parts)
    independent = nothing
    for i in eachindex(original)
        parts.blocked[i] || continue
        site = stmts[i] = original[i]
        site isa Union{Observe,Sample} &&
        site.lhs isa Symbol &&
        isexpr(site.rhs, :call) &&
        simple_argument(site.rhs) || continue
        name = site.lhs
        if site isa Observe
            length(get(parts.users, name, ())) == 1 &&
            !haskey(scope.conditioned, name) &&
            !WrenCore.occurs_in_expr(syntax(site.rhs), name) || continue
            stmts[i] = trace_density(scope, site, get(scope.args, name, nothing))
            continue
        end
        get(parts.writes, name, 0) == 1 && !haskey(scope.args, name) || continue
        data = get(scope.conditioned, name, nothing)
        data isa Union{NamedTuple,Array{Float64}} || continue
        independent === nothing && (independent = independent_data(scope.conditioned))
        independent || continue
        stmts[i] =
            data isa NamedTuple ? trace_child(scope, site, data) :
            trace_density(scope, site, data)
    end
    return stmts
end

# Conditioned arrays can alias each other across submodel boundaries.
function independent_data(conditioned)
    arrays = AbstractArray[]
    for value in values(conditioned)
        for x in (value isa NamedTuple ? values(value) : (value,))
            plain_data(x) || return false
            x isa AbstractArray || continue
            any(a -> Base.mightalias(a, x), arrays) && return false
            push!(arrays, x)
        end
    end
    return true
end

# Read a single ordinary method without running its body or a generator.
# A model call and a density method can both depend on dynamic dispatch.
function single_body(f, types)
    ms = methods(f, types)
    length(ms) == 1 || return nothing
    m = first(ms)
    (m.isva || isdefined(m, :generator)) && return nothing
    Tuple{typeof(f),types.parameters...} <: m.sig || return nothing
    bodies = Base.code_lowered(f, types; generated=false)
    return length(bodies) == 1 ? only(bodies).code : nothing
end

# @wren embeds its statements and evaluator in the constructor. The actual
# constructor still runs. Replace the evaluator only for this definition,
# including when a local binding or a more specific method wins dispatch.
struct ChildEvaluator{F,G}
    evaluate::G
end

with_evaluator(m, plan) = m
function with_evaluator(m::Model{A,C,F}, plan::ChildEvaluator{F}) where {A,C,F}
    # Pass summaries straight to the child evaluator. Recursing through
    # PreparedEvaluator here can make Julia lose the type of the score.
    prepared = plan.evaluate
    inputs = merge(m.args, NamedTuple{(SUMMARY_ARG,)}((prepared.data,)))
    return Model(
        m.name,
        inputs,
        m.stmts,
        m.mod;
        conditioned=m.conditioned,
        enzyme_copy_argnames=m.enzyme_copy_argnames,
        _unsafe_reuse_evaluation_fn=prepared.evaluate,
        _unsafe_skip_dealias=true,
    )
end

function trace_child(scope, site, data)
    f = binding(scope, first(site.rhs.args))
    f isa Function && Base.issingletontype(typeof(f)) || return site
    n = length(site.rhs.args) - 1
    code = single_body(f, NTuple{n,Any})
    code === nothing && return site
    isempty(code) && return site
    names = first(code)
    names isa NTuple{n,Symbol} && allunique(names) || return site
    constructors = filter(
        s -> isexpr(s, :call, 7) && s.args[6] isa WrenStmts && s.args[7] isa Module,
        code,
    )
    evaluators =
        filter(s -> isexpr(s, :call, 3) && s.args[2] isa WrenCore.EvaluationFn, code)
    length(constructors) == length(evaluators) == 1 || return site
    stmts, mod = only(constructors).args[6:7]
    args = NamedTuple{names}(ntuple(_ -> nothing, n))
    child = Scope(mod, args, data, scope.aggressive, false)
    original = stmts.stmts
    all(s -> scan_statement!(child, s), original) || return site
    reduced = copy(original)
    for (i, s) in pairs(original)
        s isa Sample &&
        s.lhs isa Symbol &&
        !haskey(args, s.lhs) &&
        isexpr(s.rhs, :call) &&
        simple_argument(s.rhs) || continue
        y = observations(child, s, s.lhs)
        y isa Array && length(y) > 1 || continue
        reduced[i] = trace_density(child, s, y)
    end
    all(i -> original[i] === reduced[i], eachindex(original)) && return site
    evaluate = prepare_evaluator((; args, mod), original, reduced, child)
    F = typeof(only(evaluators).args[2])
    plan = ChildEvaluator{F,typeof(evaluate)}(evaluate)
    rhs = :($with_evaluator($(syntax(site.rhs)), $(QuoteNode(plan))))
    return Rewrite(
        site,
        WrenCore._with_rhs(site, rhs),
        scope,
        :($(!)($(WD.within_compile)())),
    )
end

# A field can hold a scalar or one value per observation. Hoist scalar
# broadcasts out of the row loop. A different shape or element type keeps
# the original density, including for AD types with their own dispatch.
density_input(x, y) = x isa Float64 || (x isa Array{Float64} && size(x) == size(y))
density_term(f, xs::Number...) = f(xs...)
density_term(f, xs...) = Base.broadcasted(f, xs...)

const DENSITY_ARG = gensym(:density)
const DENSITY_OPS =
    Base.IdSet{Any}((+, -, *, /, abs, abs2, exp, log, log1p, sqrt, WD.loggamma))

function trace_broadcast(op, args)
    op in DENSITY_OPS || return nothing
    valid =
        op === (-) ? length(args) in (1, 2) :
        op === (+) || op === (*) ? length(args) >= 2 :
        op === (/) ? length(args) == 2 : length(args) == 1
    valid || return nothing
    all(
        a ->
            a isa Union{Int,Float64,Expr} ||
            (a isa QuoteNode && a.value isa Array{Float64}),
        args,
    ) || return nothing
    if all(a -> a isa Union{Int,Float64,QuoteNode}, args) && any(a -> a isa QuoteNode, args)
        vals = map(a -> a isa QuoteNode ? a.value : a, args)
        if length(args) == 1
            all(x -> valid_input(op, x) && (op !== WD.loggamma || x > 0), only(vals)) ||
                return nothing
        end
        return QuoteNode(broadcast(op, vals...))
    end
    return Expr(:call, density_term, op, args...)
end

# Trace only a sum of one fused broadcast. Follow SSA uses and local
# field bindings. A jump, an unknown call or a second reduction ends the
# trace. Never run the model at a guessed point to choose a branch.
function density_rows(scope, D, y)
    code = single_body(logdensityof, Tuple{D,typeof(y)})
    code === nothing && return nothing
    length(code) <= 128 || return nothing
    fields = methods(getproperty, Tuple{D,Symbol})
    length(fields) == 1 && first(fields).module === Base || return nothing
    values =
        Dict{Any,Any}(Core.SlotNumber(2)=>DENSITY_ARG, Core.SlotNumber(3)=>QuoteNode(y))
    function resolve(x)
        if x isa GlobalRef
            f = binding(scope, x)
            return f isa Function ? f : nothing
        end
        return x isa Union{Int,Float64,QuoteNode} ? x : get(values, x, nothing)
    end
    for (i, stmt) in pairs(code)
        stmt isa Core.ReturnNode && return nothing
        assignment = isexpr(stmt, :(=), 2)
        assignment && !(first(stmt.args) isa Core.SlotNumber) && return nothing
        x = assignment ? last(stmt.args) : stmt
        v = if isexpr(x, :call)
            f = resolve(first(x.args))
            args = map(resolve, x.args[2:end])
            if f === getproperty && length(args) == 2 && first(args) === DENSITY_ARG
                field = last(args)
                field isa QuoteNode && field.value isa Symbol && hasfield(D, field.value) || return nothing
                :($getfield($DENSITY_ARG, $field))
            elseif f === Base.broadcasted && length(args) >= 2
                trace_broadcast(first(args), args[2:end])
            elseif f === Base.materialize && length(args) == 1 && i == length(code)-2
                only(args)
            elseif f === sum && length(args) == 1 && i == length(code)-1
                last(code) isa Core.ReturnNode &&
                isdefined(last(code), :val) &&
                last(code).val === Core.SSAValue(i) &&
                last(x.args) === Core.SSAValue(i-1) || return nothing
                rows = only(args)
                rows isa Expr && first(rows.args) === density_term || return nothing
                return rows
            end
        else
            resolve(x)
        end
        v === nothing && return nothing
        values[Core.SSAValue(i)] = v
        assignment && (values[first(stmt.args)] = v)
    end
    return nothing
end

# Keep Wren's observe path. Consume each term once without materializing
# its broadcast. The ordinary distribution still reaches custom accumulators.
struct DensitySum{T}
    rows::T
end
function WrenCore.logdensityof(d::DensitySum, y)
    rows = d.rows
    rows isa Number && return sum(rows)
    total = 0.0
    for i in CartesianIndices(axes(rows))
        total += rows[i]
    end
    return total
end

function trace_density(scope, site, y)
    y isa Array{Float64} && length(y) > 1 || return site
    D = binding(scope, first(site.rhs.args))
    D isa Type &&
    Base.unwrap_unionall(D) isa DataType &&
    isstructtype(D) &&
    !known_function(D) &&
    parentmodule(D) === scope.mod || return site
    rows = density_rows(scope, D, y)
    rows === nothing && return site
    # The wrapper may stand in for the distribution only when Wren uses
    # the standard observation methods. Preserve specialized dispatch.
    types = Tuple{StandardAccumulator,typeof(y),Any,D,typeof(y),Val{site.name}}
    all(m -> m.module === WrenCore, methods(WrenCore.accumulate_observe!!, types)) ||
        return site
    if site isa Sample
        all(m -> m.module === WrenCore, methods(WrenCore.is_submodel, Tuple{Type{<:D}})) ||
            return site
    end
    valid = :($DENSITY_ARG isa $D)
    for field in fieldnames(D)
        valid = :(
            $valid &&
            $isdefined($DENSITY_ARG, $(QuoteNode(field))) &&
            $density_input($getfield($DENSITY_ARG, $(QuoteNode(field))), $(QuoteNode(y)))
        )
    end
    rhs = :(
        let $DENSITY_ARG = $(syntax(site.rhs))
            if $valid
                $DensitySum($rows)
            else
                $DENSITY_ARG
            end
        end
    )
    return Rewrite(
        site,
        WrenCore._with_rhs(site, rhs),
        scope,
        :($(!)($(WD.within_compile)())),
    )
end
