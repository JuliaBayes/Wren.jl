# A deterministic path followed by its only reader needs one state when
# each row reads just the previous row. Keep the array for other consumers.
previous_statement(stmts, i) = findprev(s -> !(s isa LineNumberNode), stmts, i - 1)
loop_body(body) = filter(s -> !(s isa LineNumberNode), body.args)

function lag_index(scope, x, t, lag)
    return isexpr(x, :call, 3) &&
           binding(scope, first(x.args)) === (-) &&
           x.args[2] === t &&
           x.args[3] === lag
end

@inline series_entry(x, i) = WD.within_compile() ? sum(x[i:i]) : x[i]

function replace_lag(scope, expr, name, t)
    isexpr(expr, :ref, 2) &&
        first(expr.args) === name &&
        lag_index(scope, last(expr.args), t, 1) &&
        return name
    expr isa Expr || return expr
    return Expr(expr.head, map(a -> replace_lag(scope, a, name, t), expr.args)...)
end

# Read a one-element slice on traced arrays. A scalar getindex would copy
# a value to the host on every step of the recurrence.
function series_reads(scope, expr, t)
    if isexpr(expr, :ref, 2) &&
       fixed(scope, first(expr.args)) isa Vector{Float64} &&
       (last(expr.args) === t || lag_index(scope, last(expr.args), t, 1))
        return :($series_entry($(expr.args...)))
    end
    expr isa Expr || return expr
    return Expr(expr.head, map(a -> series_reads(scope, a, t), expr.args)...)
end

function stream_observations(scope, stmt, loop, output, previous)
    (; site, idx, y) = loop
    site isa Observe && y isa Vector{Float64} || return nothing
    stmt isa Batch && (stmt.force || stmt.size !== nothing) && return nothing
    transition = output[previous]
    isexpr(transition, :for, 2) || return nothing
    header, body = transition.args
    isexpr(header, :(=), 2) && isexpr(body, :block) || return nothing
    t, range = header.args
    t isa Symbol &&
    isexpr(range, :call, 3) &&
    binding(scope, first(range.args)) === (:) &&
    range.args[2] === 2 &&
    dimensions(scope, range.args[3]) === length(y) || return nothing
    updates = loop_body(body)
    length(updates) == 1 && isexpr(only(updates), :(=), 2) || return nothing
    lhs, rhs = only(updates).args
    name = indexed(lhs, t)
    name in scope.buffers && scope.writes[name] == 3 && scope.uses[name] == 5 ||
        return nothing
    # The five uses are allocation, first write, update, one lag and one
    # observation. Checking each position also rules out aliases and escapes.
    init = previous_statement(output, previous)
    init === nothing && return nothing
    alloc = previous_statement(output, init)
    alloc === nothing && return nothing
    isexpr(output[init], :(=), 2) &&
    indexed(first(output[init].args), 1) === name &&
    isexpr(output[alloc], :(=), 2) &&
    first(output[alloc].args) === name || return nothing
    array = last(output[alloc].args)
    isexpr(array, :call) &&
    length(array.args) in (2, 3) &&
    binding(scope, first(array.args)) === zeros &&
    dimensions(scope, last(array.args)) === length(y) || return nothing
    T = length(array.args) == 2 ? Float64 : syntax(array.args[2])
    if isexpr(T, :call, 2)
        binding(scope, first(T.args)) === typeof &&
        parameter_shape(scope, last(T.args)) == () || return nothing
    elseif T !== Float64 && binding(scope, T) !== Float64
        return nothing
    end
    simple_argument(rhs) && simple_argument(last(output[init].args)) || return nothing
    step = syntax(rhs)
    newstep = replace_lag(scope, step, name, t)
    same_code(newstep, step) && return nothing
    args = copy(syntax(site.rhs).args)
    D = distribution(scope, site.rhs)
    parentmodule(D) === WD || return nothing
    slot = findfirst(a -> indexed(a, idx) === name, args)
    slot === nothing && return nothing
    for j in 2:length(args)
        j == slot ||
            (args[j] !== t && parameter_shape(scope, args[j]) == ()) ||
            return nothing
    end
    data = first(site.lhs.args)
    fixed(scope, data) === y && t !== data && t !== name || return nothing
    args[slot] = name
    law = Expr(:call, args...)
    # Preserve the conversion on every array store, including the first one.
    first_state = :($name = $(convert)($T, $(syntax(last(output[init].args)))))
    update = :($name = $(convert)($T, $(series_reads(scope, newstep, t))))
    score(i) = AddLogLikelihood(site.name, :($logdensityof($law, $series_entry($data, $i))))
    rows = WrenExpr(:block, Any[update, score(t)])
    reduced =
        WrenExpr(:block, Any[first_state, score(1), WrenExpr(:for, Any[header, rows])])
    guard = isexpr(T, :call) ? true : :($(!)($(WD.within_compile)()))
    if stmt isa Batch && D === WD.Normal && slot == 2 && length(args) == 3
        guard = :($guard && $wide_slope($(args[3])))
    end
    for i in (alloc, init, previous)
        output[i] = Rewrite(output[i], OtherStatement(nothing), scope, guard)
    end
    return Rewrite(stmt, reduced, scope, guard)
end

# Recognize a dot product with observed lagged rows. The loop bound fixes
# exactly which initial observations are conditioned on.
function lagged_score(scope, stmt)
    header, body = stmt.args
    isexpr(header, :(=), 2) && isexpr(body, :block) || return nothing
    t, range = header.args
    t isa Symbol && isexpr(range, :call, 3) && binding(scope, first(range.args)) === (:) ||
        return nothing
    steps = loop_body(body)
    length(steps) == 3 || return nothing
    binding(scope, :+) === (+) || return nothing
    init, inner, site = steps
    isexpr(init, :(=), 2) && isexpr(inner, :for, 2) && site isa Observe || return nothing
    μ, a = init.args
    μ isa Symbol &&
    !haskey(scope.args, μ) &&
    scope.writes[μ] == 2 &&
    scope.uses[μ] == 3 &&
    parameter_shape(scope, a) == () || return nothing
    data = indexed(site.lhs, t)
    y = fixed(scope, data)
    y isa Vector{Float64} && dimensions(scope, last(range.args)) === length(y) ||
        return nothing
    distribution(scope, site.rhs) === WD.Normal && length(site.rhs.args) == 3 ||
        return nothing
    _, mean, σ = site.rhs.args
    mean === μ && parameter_shape(scope, σ) == () || return nothing
    index, block = inner.args
    isexpr(index, :(=), 2) && isexpr(block, :block) || return nothing
    k, iters = index.args
    k isa Symbol &&
    k !== t &&
    isexpr(iters, :call, 3) &&
    binding(scope, first(iters.args)) === (:) &&
    iters.args[2] === 1 || return nothing
    p = dimensions(scope, last(iters.args))
    p isa Int && 0 < p < length(y) && length(y) - p > 2 * (p + 2) || return nothing
    lo = range.args[2]
    if isexpr(lo, :call, 3) && binding(scope, first(lo.args)) === (+) && last(lo.args) === 1
        dimensions(scope, lo.args[2]) === p || return nothing
    else
        fixed(scope, lo) === p + 1 || return nothing
    end
    terms = loop_body(block)
    length(terms) == 1 && isexpr(only(terms), :(+=), 2) && first(only(terms).args) === μ ||
        return nothing
    term = last(only(terms).args)
    isexpr(term, :call, 3) && binding(scope, first(term.args)) === (*) || return nothing
    _, left, right = term.args
    if indexed(right, k) isa Symbol
        left, right = right, left
    end
    β = indexed(left, k)
    parameter_shape(scope, β) == (p,) &&
    isexpr(right, :ref, 2) &&
    first(right.args) === data &&
    lag_index(scope, last(right.args), t, k) || return nothing
    X = [y[i-j] for i in (p+1):length(y), j in 1:p]
    plan = factor_design(X, view(y, (p+1):length(y)), β, a)
    plan === nothing && return nothing
    return AddLogLikelihood(site.name, :($regression_score($(plan.args...), $σ)))
end
