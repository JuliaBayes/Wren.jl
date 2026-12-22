# A deterministic path followed by its only reader needs one state when
# each row reads just the previous row. Keep the array for other consumers.
is_statement(s) = !(s isa LineNumberNode)
previous_statement(stmts, i) = findprev(is_statement, stmts, i - 1)

function only_statement(body)
    i = findfirst(is_statement, body.args)
    i === nothing && return nothing
    findnext(is_statement, body.args, i + 1) === nothing || return nothing
    return body.args[i]
end

function lag_index(scope, x, t, lag)
    return calls(scope, x, -, 2) && x.args[2] === t && x.args[3] === lag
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

# When a scale only enters the next variance squared, the variance itself
# is the state. Signed terms can cancel, making the rounding of sqrt
# observable. Only accept sums and products of squares and nonnegative terms.
function variance_lag(scope, x, name, factors)
    if calls(scope, x, abs2, 1) || (calls(scope, x, ^, 2) && x.args[3] === 2)
        return x.args[2] === name ? name : x
    elseif x isa Symbol && x !== name && parameter_shape(scope, x) == ()
        push!(factors, x)
        return x
    elseif x isa DataNumber
        return x >= 0 ? x : nothing
    end
    isexpr(x, :call) && binding(scope, first(x.args)) in (+, *) || return nothing
    terms = map(a -> variance_lag(scope, a, name, factors), x.args[2:end])
    return any(isnothing, terms) ? nothing : Expr(:call, first(x.args), terms...)
end

nonnegative_factors(xs...) = all(x -> x >= 0, xs)

@inline function variance_score(y, μ, v)
    # Avoid squaring a large residual before division. Subnormal variances
    # can overflow even the quotient, so use the original standardization.
    v < floatmin(Float64) && return logdensityof(WD.Normal(μ, sqrt(v)), y)
    δ = y - μ
    return -(δ * (δ / v) + log(v) + WD.log2π) / 2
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
    calls(scope, range, (:), 2) &&
    range.args[2] === 2 &&
    dimensions(scope, range.args[3]) === length(y) || return nothing
    assignment = only_statement(body)
    isexpr(assignment, :(=), 2) || return nothing
    lhs, rhs = assignment.args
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
    transition_loop(step, term) =
        WrenExpr(:for, Any[header, WrenExpr(:block, Any[step, term])])
    body = transition_loop(update, score(t))
    guard = isexpr(T, :call) ? true : :($(!)($(WD.within_compile)()))
    if stmt isa Batch && D === WD.Normal && slot == 2 && length(args) == 3
        guard = :($guard && $wide_slope($(args[3])))
    elseif D === WD.Normal && slot == 3 && calls(scope, newstep, sqrt, 1)
        variance = last(newstep.args)
        factors = Symbol[]
        next = variance_lag(scope, variance, name, factors)
        if next !== nothing && !same_code(next, variance)
            # Score the initial scale as supplied, before squaring it.
            use_variance = :($T === $Float64 && $nonnegative_factors($(factors...)))
            start = :($name = $(abs2)($name))
            step = :($name = $(convert)($T, $(series_reads(scope, next, t))))
            term = AddLogLikelihood(
                site.name,
                :($variance_score($series_entry($data, $t), $(args[2]), $name)),
            )
            fast = WrenExpr(:block, Any[start, transition_loop(step, term)])
            body = WrenExpr(:if, Any[use_variance, fast, body])
        end
    end
    reduced = WrenExpr(:block, Any[first_state, score(1), body])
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
    t isa Symbol && calls(scope, range, (:), 2) || return nothing
    steps = filter(is_statement, body.args)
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
    k isa Symbol && k !== t && calls(scope, iters, (:), 2) && iters.args[2] === 1 ||
        return nothing
    p = dimensions(scope, last(iters.args))
    p isa Int && 0 < p < length(y) && length(y) - p > 2 * (p + 2) || return nothing
    lo = range.args[2]
    if calls(scope, lo, +, 2) && last(lo.args) === 1
        dimensions(scope, lo.args[2]) === p || return nothing
    else
        fixed(scope, lo) === p + 1 || return nothing
    end
    add = only_statement(block)
    isexpr(add, :(+=), 2) && first(add.args) === μ || return nothing
    term = last(add.args)
    calls(scope, term, *, 2) || return nothing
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
