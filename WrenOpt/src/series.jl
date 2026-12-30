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

# In v[t] = a + b*residual² + c*v[t-1], the data constrain a/(1-b-c).
# At c=(1-b)/2 the slope of logit(c/(1-b)) against log(a) at a
# fixed stationary variance is -2. This shear has unit determinant.
persistence_shift(a, center) = 2*(center-log(max(a, floatmin(Float64))))

function persistence_coordinates!(scope, output, before, variance, path, y)
    calls(scope, variance, +, 3) || return
    (; name, t, data, args) = path
    a = b = c = nothing
    for term in variance.args[2:end]
        if term isa Symbol
            a = term
        elseif calls(scope, term, *, 2)
            _, u, v = term.args
            if u === name || v === name
                c = u === name ? v : u
            else
                b, square = u isa Symbol ? (u, v) : (v, u)
                calls(scope, square, abs2, 1) ||
                    (calls(scope, square, ^, 2) && square.args[3]===2) ||
                    return
                diff = square.args[2]
                calls(scope, diff, -, 2) || return
                _, prev, center = diff.args
                same_code(center, args[2]) &&
                isexpr(prev, :ref, 2) &&
                prev.args[1]===data &&
                lag_index(scope, prev.args[2], t, 1) || return
            end
        end
    end
    b isa Symbol && a !== b || return
    prior = free_site(scope, output, c, before, (WD.TruncatedFlat, WD.Uniform), ())
    prior === nothing && return
    free_site(scope, output, a, prior.i, (WD.PositiveFlat,), ()) === nothing && return
    length(prior.rhs.args)==3 || return
    _, lo, hi = prior.rhs.args
    fixed(scope, lo)==0 &&
    calls(scope, hi, -, 2) &&
    fixed(scope, hi.args[2])==1 &&
    hi.args[3]===b || return
    stats = centered_moments(y)
    stats === nothing && return
    # The midpoint of each prior interval gives a reference a of one
    # quarter the sample variance. Changing units shifts both logs.
    scale = stats.ss / (4*(stats.n-1))
    positive_scale(scale) || return
    shift = :($persistence_shift($a, $(log(scale))))
    law = :($Coefficient($(prior.rhs), 1.0, $shift))
    output[prior.i] = WrenCore._with_rhs(prior.site, law)
end

@inline function variance_score(y, μ, v)
    # Avoid squaring a large residual before division. Subnormal variances
    # can overflow even the quotient, so use the original standardization.
    v < floatmin(Float64) && return logdensityof(WD.Normal(μ, sqrt(v)), y)
    δ = y - μ
    return -(δ * (δ / v) + log(v) + WD.log2π) / 2
end

# A block of 16 such variances keeps the product and its reciprocal
# between 2^-480 and 2^480. Flush at each boundary, even on a fallback.
@inline function variance_step(state, y, μ, v, t)
    score, product = state
    if 0x1p-30 <= v <= 0x1p30
        δ = y-μ
        score -= (δ*(δ/v)+WD.log2π)/2
        product *= v
    else
        score += variance_score(y, μ, v)
    end
    if iszero((t-1)%16)
        return score-log(product)/2, 1.0
    end
    return score, product
end
variance_total(state) = state[1]-log(state[2])/2

const SERIES_TOTAL = gensym(:total)

# Match the shared-scale BatchedNormal, including squaring before division.
@inline function batch_normal_score(ss, σ, n)
    return -ss / (2 * abs2(σ)) - n * (log(σ) + WD.log2π / 2)
end

function series_path(scope, stmt, loop, output, previous)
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
    D = distribution(scope, site.rhs)
    D !== nothing && parentmodule(D) === WD || return nothing
    args = copy(syntax(site.rhs).args)
    slot = findfirst(a -> indexed(a, idx) === name, args)
    slot === nothing && return nothing
    for j in 2:length(args)
        j == slot ||
            (args[j] !== t && parameter_shape(scope, args[j]) == ()) ||
            return nothing
    end
    data = first(site.lhs.args)
    fixed(scope, data) === y && t !== data && t !== name || return nothing
    return (; alloc, init, name, T, t, header, data, D, slot, args, newstep)
end

function stream_observations(scope, stmt, loop, output, previous)
    path = series_path(scope, stmt, loop, output, previous)
    path === nothing && return nothing
    (; alloc, init, name, T, t, header, data, D, slot, args, newstep) = path
    site = loop.site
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
    if D === WD.Normal && slot == 3 && calls(scope, newstep, sqrt, 1)
        variance = last(newstep.args)
        factors = Symbol[]
        next = variance_lag(scope, variance, name, factors)
        if next !== nothing && !same_code(next, variance)
            scope.aggressive &&
                persistence_coordinates!(scope, output, alloc, next, path, loop.y)
            # Score the initial scale as supplied, before squaring it.
            use_variance = :(
                $T === $Float64 &&
                $(!)($(WD.within_compile)()) &&
                $nonnegative_factors($(factors...))
            )
            start = :($name = $(abs2)($name))
            step = :($name = $(convert)($T, $(series_reads(scope, next, t))))
            state = SERIES_TOTAL
            init_state = :($state = (0.0, 1.0))
            add = :($state = $variance_step($state, $data[$t], $(args[2]), $name, $t))
            total = AddLogLikelihood(site.name, :($variance_total($state)))
            fast =
                WrenExpr(:block, Any[start, init_state, transition_loop(step, add), total])
            body = WrenExpr(:if, Any[use_variance, fast, body])
        end
    end
    reduced = WrenExpr(:block, Any[first_state, score(1), body])
    if stmt isa Batch && D === WD.Normal && slot == 2 && length(args) in (2, 3)
        σ = length(args) == 2 ? 1.0 : args[3]
        guard = :($guard && $wide_slope($σ))
        # Keep each state update and store conversion in order. Only the
        # final sum of squares needs the common scale and normalizer.
        ss = SERIES_TOTAL
        square(i) = :($(abs2)($(-)($data[$i], $name)))
        start = :($ss = $(square(1)))
        add = :($ss = $(+)($ss, $(square(t))))
        total =
            AddLogLikelihood(site.name, :($batch_normal_score($ss, $σ, $(length(loop.y)))))
        fast =
            WrenExpr(:block, Any[first_state, start, transition_loop(update, add), total])
        native = :($T === $Float64 && $σ isa $Float64 && $(!)($(WD.within_compile)()))
        reduced = WrenExpr(:if, Any[native, fast, reduced])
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

# The four entries multiply 1, the integrated coefficient, the previous
# prediction and the previous observation. Reject products of two live terms.
function affine_row(scope, expr, μ, lag=nothing, data=nothing, t=nothing)
    expr === μ && return (0, 1.0, 0, 0)
    lag !== nothing && expr === lag && return (0, 0, 1.0, 0)
    if data !== nothing &&
       isexpr(expr, :ref, 2) &&
       first(expr.args)===data &&
       lag_index(scope, last(expr.args), t, 1)
        return (0, 0, 0, 1.0)
    end
    if expr isa DataNumber || (
        expr isa Symbol &&
        expr !== t &&
        (fixed(scope, expr) isa Real || parameter_shape(scope, expr)==())
    )
        return (expr, 0, 0, 0)
    end
    isexpr(expr, :call) || return nothing
    op = binding(scope, first(expr.args))
    op in (+, -, *) && length(expr.args)>=3 || return nothing
    row = affine_row(scope, expr.args[2], μ, lag, data, t)
    for arg in expr.args[3:end]
        b = affine_row(scope, arg, μ, lag, data, t)
        (row===nothing || b===nothing) && return nothing
        if op===(*)
            if any(x->x!==0, Base.tail(b))
                any(x->x!==0, Base.tail(row)) && return nothing
                row, b = b, row
            end
            row = map(x -> x===0 ? 0 : :($(*)($x, $(b[1]))), row)
        else
            row = map((x, y)->y===0 ? x : :($op($x, $y)), row, b)
        end
    end
    return row
end

# Carry the conditional mean and the response to a one-standard-deviation
# move in μ. Scaling that response after every observation keeps even an
# unstable recurrence from forming powers of its feedback coefficient.
function filter_coefficient(y, d, σ, initial, update)
    σ = float(σ)
    if !WD.within_compile() && abs(update[3])<=1
        # A stable recurrence needs just the three cross products of
        # the residual and its sensitivity. Integrate the prior once.
        a, b, c, e = update
        f, g = initial[1]+initial[2]*d.μ, initial[2]*d.σ
        u = v = w = zero(f+g+σ)
        for x in y
            r = x-f
            u += r*r
            v += r*g
            w += g*g
            f = a+b*d.μ+c*f+e*x
            g = b*d.σ+c*g
        end
        h = σ^2+w
        shift = v/h
        residual = u-v*shift
        if residual>sqrt(eps())*u && isfinite(h)
            score = length(y)*group_normalizer(σ)-(log1p(w/σ^2)+residual/σ^2)/2
            return (; score, m=d.μ+d.σ*shift, s=d.σ*σ/sqrt(h))
        end
    end
    a, b, c, e = update
    m, s = d.μ, d.σ
    f, g = initial[1]+initial[2]*m, initial[2]*s
    score = zero(σ)
    for i in eachindex(y)
        x = series_entry(y, i)
        width = hypot(σ, g)
        δ = x-f
        score -= (WD.log2π+2log(width)+(δ/width)^2)/2
        step = (δ/width)*(g/width)
        shrink = σ/width
        # A diffuse prior can make the correction cancel the entire
        # prediction. Work back from the observation in that case.
        fitted = ifelse(abs(g)>σ, x-δ*shrink^2, f+g*step)
        if i==firstindex(y)
            slope = ifelse(iszero(initial[2]), one(initial[2]), initial[2])
            m = ifelse(abs(g)>σ, (fitted-initial[1])/slope, m+s*step)
        else
            m += s*step
        end
        f = a+b*m+c*fitted+e*x
        g = b*(s*shrink)+c*(g*shrink)
        s *= shrink
    end
    return (; score, m, s)
end
function filtered_law(args...)
    fit = filter_coefficient(args...)
    return WD.Normal(fit.m, fit.s)
end

function step_factor(scope, expr, target)
    same_code(expr, target) && return 1.0
    calls(scope, expr, *, 2) || return nothing
    _, a, b=expr.args
    same_code(a, target) && return b
    same_code(b, target) && return a
    return nothing
end

function ar_update(scope, prior, y, σ, initial, step, name, t)
    calls(scope, step, +, 2) || return nothing
    μ=prior.site.lhs
    scale=step_factor(scope, initial, :($μ[1]))
    (scale===nothing || scale===t) && return nothing
    _, lag, fresh=step.args
    a=step_factor(scope, lag, name)
    if a===nothing
        lag, fresh=fresh, lag
        a=step_factor(scope, lag, name)
    end
    a!==nothing && a!==t && parameter_shape(scope, a)==() || return nothing
    same_code(step_factor(scope, fresh, :($μ[$t])), scale) || return nothing
    multiplier=fixed(scope, scale)==1 ? nothing : scale
    noise=sampled_scale(scope, σ) ? σ : fixed(scope, σ)
    return path_update(scope, prior, multiplier, y, noise, fixed(scope, a)==1 ? nothing : a)
end

function normal_series(model; innovations=false)
    original = original_statements(model)
    any(s->isexpr(s, :for, 2), original) || return nothing
    stmts = filter(is_statement, original)
    if last(stmts) isa ReturnStatement
        simple_argument(pop!(stmts).expr) || return nothing
    end
    length(stmts)>=5 &&
    isexpr(stmts[end-1], :for, 2) &&
    (last(stmts) isa Batch || isexpr(last(stmts), :for, 2)) || return nothing
    prefix = stmts[1:(end-4)]
    for s in prefix
        site=innovations && s isa IID ? s.tilde : s
        site isa Sample && site.lhs isa Symbol || return nothing
    end
    scope = analyze(model.mod, model.args, model.conditioned, stmts)
    scope===nothing && return nothing
    loop = observation_loop(scope, last(stmts))
    loop===nothing && return nothing
    path = series_path(scope, last(stmts), loop, stmts, length(stmts)-1)
    path===nothing && return nothing
    (; D, slot, args) = path
    D===WD.Normal && slot==2 && length(args)==3 || return nothing
    return (; scope, stmts, prefix, loop, path)
end

function series_marginal(model, names)
    length(names)<=1 || return nothing
    terms = normal_series(model; innovations=true)
    terms === nothing && return nothing
    (; scope, stmts, prefix, loop, path) = terms
    (; args, init, t, data, name, newstep) = path
    σ = args[3]
    sampled_scale(scope, σ) || positive_scale(fixed(scope, σ)) || return nothing
    for (i, p) in pairs(prefix)
        μ = p isa IID ? p.tilde.lhs : p.lhs
        (isempty(names) || μ in names) &&
        μ!==σ &&
        μ!==t &&
        !haskey(scope.conditioned, μ) &&
        !haskey(scope.args, μ) &&
        scope.writes[μ]==1 || continue
        prior = site_call(scope, p)
        prior!==nothing && prior.D===WD.Normal || continue
        T=path.T
        (
            T === Float64 ||
            binding(scope, T)===Float64 ||
            (
                calls(scope, T, typeof, 1) && (
                    (prior.shape==() && last(T.args)===μ) ||
                    fixed(scope, last(T.args)) isa Float64
                )
            )
        ) || continue
        any(s->s!==p && WrenCore.occurs_in_expr(syntax(s), μ), prefix) && continue
        initial=syntax(last(stmts[init].args))
        if isempty(prior.shape)
            d = prior_law(scope, prior)
            d isa WD.Normal && WD.masstype(d, 0)===Float64 || continue
            start = affine_row(scope, initial, μ)
            step = affine_row(scope, newstep, μ, name, data, t)
            (start===nothing || step===nothing || (start[2]===0 && step[2]===0)) && continue
            inputs =
                (data, QuoteNode(d), σ, Expr(:tuple, start[1:2]...), Expr(:tuple, step...))
            term = :($filter_coefficient($(inputs...)).score)
            law = :($filtered_law($(inputs...)))
        else
            change=ar_update(scope, prior, loop.y, σ, initial, newstep, name, t)
            change===nothing && continue
            term, law=change.evidence, change.law
        end
        retained = deleteat!(copy(prefix), i)
        push!(retained, AddLogLikelihood(loop.site.name, term))
        reduced =
            inference_model(model, scope, [retained; ReturnStatement(nothing)], :marginal)
        draw = WrenCore._with_rhs(prior.site, law)
        conditional = inference_model(
            model,
            scope,
            [retained; draw; ReturnStatement(nothing)],
            :conditional,
        )
        return reconstruction(model, reduced, conditional)
    end
    return nothing
end
