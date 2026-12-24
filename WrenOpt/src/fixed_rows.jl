# Use a nearby origin to retain sub-ulp offsets. Normalize the weights before
# squaring them, so even a very precise observation has weight at most one.
function weighted_normal(y, σ; aggressive=false)
    length(y) == length(σ) && !isempty(y) || return nothing
    all(isfinite, y) && all(positive_scale, σ) || return nothing
    scale, i = findmin(σ)
    origin = Float64(y[i])
    weight = sum(s -> abs2(scale / s), σ)
    offset = sum(j -> abs2(scale / σ[j]) * (y[j] - origin), eachindex(y)) / weight
    ss = sum(j -> abs2(((y[j] - origin) - offset) / σ[j]), eachindex(y))
    width = scale / sqrt(weight)
    norm = aggressive ? 0.0 : -sum(log, σ) - length(y) * WD.log2π / 2
    peak = norm - ss / 2
    isfinite(peak) && width > 0 || return nothing
    return (; origin, offset, width, peak, norm, residual=sqrt(ss), n=length(y))
end

@inline function normal_kernel(μ, s, scale)
    z = ((μ - s.origin) - s.offset) / s.width
    return s.norm - s.n * log(scale) - (abs2(z / scale) + abs2(s.residual / scale)) / 2
end

@inline function score(
    d::WD.Normal,
    s::NamedTuple{(:origin, :offset, :width, :peak, :norm, :residual, :n)},
)
    return normal_kernel(d.μ, s, d.σ)
end

function row_factor(scope, expr, idx, n, op)
    isexpr(expr, :call, 3) || return nothing
    f, a, b = expr.args
    if idx === nothing
        f === (op === (+) ? :.+ : :.*) || return nothing
    else
        binding(scope, f) === op || return nothing
    end
    data(x) = idx === nothing ? fixed(scope, x) : indexed_vector(scope, x, idx, n)
    e = data(b)
    if !(e isa Vector{Float64})
        a, e = b, data(a)
    end
    e isa Vector{Float64} && length(e) == n || return nothing
    return a, e
end

function exposures(scope, expr, idx, n)
    pair = row_factor(scope, expr, idx, n, *)
    pair === nothing && return nothing
    a = first(pair)
    a isa Symbol && a !== idx && parameter_shape(scope, a) == () || return nothing
    return pair
end

function poisson_exposure(y, e; aggressive=false)
    all(valid_count, y) || return nothing
    all(t -> isfinite(t) && t >= 0, e) || return nothing
    total, exposure = sum(Float64, y), sum(e)
    isfinite(exposure) && exposure > 0 || return nothing
    # Retain every original factorial and exposure term at the empirical rate.
    center = iszero(total) ? 1.0 : total / exposure
    if aggressive
        # A positive count at zero exposure is impossible for every rate.
        any(i -> iszero(e[i]) && !iszero(y[i]), eachindex(y)) && return nothing
        peak = 0.0
    else
        peak = sum(i -> logdensityof(WD.Poisson(center * e[i]), y[i]), eachindex(y))
    end
    isfinite(peak) && isfinite(center) && center > 0 || return nothing
    return (; total, exposure, center, peak)
end

@inline function score(d::WD.Poisson, s::NamedTuple{(:total, :exposure, :center, :peak)})
    rate = d.λ * one(s.exposure)
    # Array backends evaluate both arms. Never take log(0) for an empty count.
    empty = iszero(s.total)
    x = ifelse(empty, one(rate), rate)
    value = s.peak + s.total * (log(x) - log(s.center)) - s.exposure * (x - s.center)
    return ifelse(empty, -s.exposure * rate, value)
end

# Independent Poisson counts add. Their allocation given the total is
# multinomial with probabilities proportional to exp(offset), independent
# of the shared log rate. Keep its contribution in the score at the mode.
function poisson_offsets(y, offset; aggressive=false)
    all(valid_count, y) && all(isfinite, offset) || return nothing
    total = sum(Float64, y)
    anchor = maximum(offset)
    mass = log(sum(x -> exp(x - anchor), offset))
    iszero(total) && return (; total, anchor, mass, correction=0.0)
    center = log(total) - mass
    peak = 0.0
    if !aggressive
        peak = sum(eachindex(y)) do i
            logdensityof(WD.PoissonLog(center + (offset[i] - anchor)), y[i])
        end
    end
    isfinite(peak) || return nothing
    correction = -peak - (WD.log2π + log(total)) / 2
    return (; total, anchor, mass, correction)
end

@inline function score(
    d::WD.PoissonLog,
    s::NamedTuple{(:total, :anchor, :mass, :correction)},
)
    η = (d.logλ + s.anchor) + s.mass
    return score(WD.PoissonLog(η), (; z=0.0, n=1, rate=s.total, s.correction))
end

function grouped_parameter(scope, expr, idx, n)
    isexpr(expr, :ref, 2) || return nothing
    p, key = expr.args
    p isa Symbol && p !== idx && parameter_shape(scope, p) isa Tuple{Int} || return nothing
    g = idx === nothing ? fixed(scope, key) : indexed_vector(scope, key, idx, n)
    g isa Vector{<:Base.BitInteger} && length(g) == n || return nothing
    return p, g
end

function varying_trials(y, trials, reversed=nothing; aggressive=false)
    trials isa Integer ||
        (trials isa AbstractVector{<:Integer} && length(trials) == length(y)) ||
        return nothing
    yes = no = coefficient = 0.0
    for i in eachindex(y)
        t = group_value(trials, i)
        isinteger(y[i]) && 0 <= y[i] <= t || return nothing
        n, k = Float64(t), Float64(y[i])
        !aggressive && t > 1 && (coefficient += WD.logbinom(n, k))
        flip = reversed !== nothing && reversed[i]
        yes += flip ? n - k : k
        no += flip ? k : n - k
    end
    return (; z=zero(eltype(y)), yes, no, coefficient)
end

function failure_coefficient(k, r)
    return iszero(k) ? 0.0 : -log(k+r) - WD._logbeta(r, k+1)
end

# The shapes can vary even when the natural parameter of interest is shared.
# Keep the row normalizers: the sum of log Γ(aᵢ) is not log Γ(sum(aᵢ)).
function varying_shapes(D, y, a; aggressive=false)
    all(positive_scale, a) || return nothing
    shape = sum(Float64, a)
    isfinite(shape) || return nothing
    if D === WD.NegativeBinomial
        all(valid_count, y) || return nothing
        coefficient =
            aggressive ? 0.0 :
            sum(i -> failure_coefficient(Float64(y[i]), Float64(a[i])), eachindex(y))
        no = sum(Float64, y)
        isfinite(no) && isfinite(coefficient) || return nothing
        return (; z=zero(eltype(y)), yes=shape, no, coefficient)
    end
    all(eachindex(y)) do i
        isfinite(y[i]) && (y[i] > 0 || (D === WD.Gamma && iszero(y[i]) && isone(a[i])))
    end || return nothing
    rate = D === WD.Gamma ? sum(Float64, y) : sum(x -> inv(Float64(x)), y)
    isfinite(rate) || return nothing
    aggressive && return (; shape, rate, constant=0.0)
    constant = sum(eachindex(y)) do i
        iszero(y[i]) && return 0.0
        α = Float64(a[i])
        power = D === WD.Gamma ? α-1 : -α-1
        power * log(Float64(y[i])) - WD.loggamma(α)
    end
    isfinite(constant) || return nothing
    return (; shape, rate, constant)
end

# A Gamma scale and a Gaussian variance have the same log density terms.
gamma_scale_kernel(θ, s) = s.constant - s.shape * log(θ) - s.rate / θ
shape_score(::Type{WD.Gamma}, θ, s) = gamma_scale_kernel(θ, s)
shape_score(::Type{WD.InverseGamma}, θ, s) = s.constant + s.shape * log(θ) - s.rate * θ
shape_score(::Type{WD.NegativeBinomial}, p, s) = score(WD.Bernoulli(p), s)

# Write a row scale as θ * e[i] or θ / e[i]. Inverting a rate reverses
# the direction of the adjustment, including the sign of its log Jacobian.
function row_scales(scope, expr, idx, n)
    scale = indexed_vector(scope, expr, idx, n)
    rate = false
    if scale isa Vector{Float64}
        θ, e, divide = 1.0, scale, false
    elseif calls(scope, expr, /, 2) &&
           parameter_shape(scope, expr.args[2]) == () &&
           isexpr(last(expr.args), :ref)
        θ, e, divide = expr.args[2], indexed_vector(scope, last(expr.args), idx, n), true
        e isa Vector{Float64} || return nothing
    else
        rate = isexpr(expr, :call) && reciprocal(scope, expr, last(expr.args))
        pair = exposures(scope, rate ? last(expr.args) : expr, idx, n)
        pair === nothing && return nothing
        θ, e = pair
        divide = rate
    end
    all(positive_scale, e) || return nothing
    return (; θ, e, divide, rate)
end

# The original scale combines the parameter with a Float64 exposure.
common_scale(s) = s.rate ? :($(/)(1.0, $(s.θ))) : :($(*)($(s.θ), 1.0))

function rescale(y, scales; aggressive=false)
    (; e, divide) = scales
    data = divide ? y .* e : y ./ e
    all(i -> iszero(y[i]) || !iszero(data[i]), eachindex(y)) || return nothing
    jac = aggressive ? 0.0 : sum(log, e)
    return data, divide ? -jac : jac
end

function scaled_rows(scope, D, args, idx, y)
    length(args) == (D === WD.Exponential ? 2 : 3) || return nothing
    scales = row_scales(scope, last(args), idx, length(y))
    scales === nothing && return nothing
    shape = args[2:(end-1)]
    any(a -> WrenCore.occurs_in_expr(a, idx), shape) && return nothing
    transformed = rescale(y, scales; aggressive=scope.drop_constants)
    transformed === nothing && return nothing
    data, jac = transformed
    s = summarize(D, data, fixed(scope, args[2]); aggressive=scope.drop_constants)
    s isa NamedTuple || return nothing
    correction = scope.drop_constants ? 0.0 : QuoteNode(jac)
    value = :($(-)(
        $score($D($(shape...), $(common_scale(scales))), $(QuoteNode(s))),
        $correction,
    ))
    return (; value, guard=true)
end

# The shape is shared, but every probability can differ. Keep the
# probability calculation intact, including its rounding at zero and one.
function shared_shape(scope, args, idx, y, assigned)
    _, r, p = args
    r === idx && return nothing
    x = indexed(p, idx)
    if assigned === nothing && x === nothing && isexpr(p, :ref, 2)
        grouped = grouped_parameter(scope, p, idx, length(y))
        grouped === nothing && return nothing
        source, selector = grouped
        weights = failure_weights(y)
        weights === nothing && return nothing
        groups = group_statistics(selector) do rows
            (;
                n=length(rows),
                z=zero(eltype(y)),
                total=sum(Float64, view(y, rows)),
                correction=0.0,
            )
        end
        groups === nothing && return nothing
        cells = (; i=nothing, j=groups.labels, groups.stats)
        value = :($group_failures($r, $source, $(QuoteNode(cells)), $(QuoteNode(weights))))
        guard = eltype(y) === Float64 || :($wide_slope($r) || $wide_slope($source))
        return (; value, guard)
    end
    inline = assigned === nothing && x === nothing
    if assigned === nothing && x isa Symbol
        probabilities = x
    else
        binding(scope, :/) === (/) && binding(scope, :+) === (+) || return nothing
        expr = inline ? p : assigned
        divide, add = inline ? (:/, :+) : (:./, :.+)
        isexpr(expr, :call, 3) && first(expr.args) === divide && expr.args[2] === r ||
            return nothing
        denom = last(expr.args)
        isexpr(denom, :call, 3) && first(denom.args) === add && denom.args[2] === r ||
            return nothing
        x = inline ? indexed(last(denom.args), idx) : last(denom.args)
        probabilities = :($(Base.broadcasted)($(/), $r, $(Base.broadcasted)($(+), $r, $x)))
    end
    parameter_shape(scope, x) == size(y) || return nothing
    plan = count_plan(y, r, x, probabilities)
    inline && plan !== nothing || return plan
    # Avoid the type-unstable comprehension generated for the inline batch.
    fallback = :($inline_count_fallback($r, $probabilities, $(QuoteNode(y))))
    return (; value=:($(plan.guard) ? $(plan.value) : $fallback), guard=true)
end

function inline_count_fallback(r, probabilities, y)
    if WD.within_compile()
        # The batched density masks log(1-p) before differentiation when
        # k = 0 and p = 1. Selecting the scalar result afterwards is too late.
        d = WD.BatchedNegativeBinomial(fill(r, size(y)), Base.materialize(probabilities))
        # Give both arms of the mask the same traced element type.
        return logdensityof(d, y .+ zero.(d.p))
    end
    return row_score(WD.NegativeBinomial, y, Ref(r), probabilities)
end

# independent(NegativeBinomial.(r, p)) places the entire array at one
# site. A vector-valued shape or a broadcasted scalar p needs the original
# distribution, even when the number of observations happens to agree.
function independent_counts(scope, site, y)
    rhs = site.rhs
    calls(scope, rhs, WrenCore.independent, 1) || return nothing
    law = last(rhs.args)
    isexpr(law, :., 2) &&
    binding(scope, first(law.args)) === WD.NegativeBinomial &&
    isexpr(last(law.args), :tuple, 2) || return nothing
    r, p = last(law.args).args
    r isa Symbol && p isa Symbol || return nothing
    return count_plan(y, r, p, p)
end

# The coefficient depends on shape and count alone, even when every
# probability differs. With small counts one reverse sum suffices for
# all rows. Keep the row formula for sparse, widely separated counts.
function failure_weights(y)
    isempty(y) && return nothing
    hi = maximum(y)
    hi <= min(length(y) ÷ 2, 10_000) && all(valid_count, y) || return nothing
    weights = zeros(Int, Int(hi))
    for k in y
        iszero(k) || (weights[Int(k)] += 1)
    end
    return reverse_counts!(weights)
end

function group_failures(r, p, cells, weights)
    value = cell_likelihood(WD.NegativeBinomial, r, p, cells)
    return value + tail_coefficient(oftype(value, r), weights)
end

function count_plan(y, r, x, probabilities)
    y isa Array || return nothing
    all(k -> isinteger(k) && 0 <= k <= 10_000, y) || return nothing
    weights = failure_weights(y)
    stats =
        weights === nothing ? (; y, offset=map(k -> WD.loggamma(Float64(k) + 1), y)) :
        (; y, weights)
    guard = :($regular_counts($r, $x, $(QuoteNode(size(y)))))
    value = :($failure_score($r, $probabilities, $(QuoteNode(stats))))
    return (; value, guard)
end

# Preserve the log-beta implementation for very large arguments where
# subtracting log-gamma terms can lose the entire log mass.
function regular_counts(r, x, dims)
    r isa Number && x isa AbstractArray && size(x) == dims || return false
    WD.within_compile() && return wide_slope(r) && wide_slope(x)
    return r isa Float64 && x isa Array{Float64} && 0 < r <= 10_000
end

function failure_score(r, probabilities, stats)
    y = stats.y
    dense = hasproperty(stats, :weights)
    # Spread the log coefficient over the rows before summing. When large
    # counts are near their means, the two full sums nearly cancel.
    average = dense ? tail_coefficient(r, stats.weights) / length(y) : zero(r)
    if WD.within_compile()
        dense || return inline_count_fallback(r, probabilities, y)
        probs = Base.materialize(probabilities)
        # Mask the argument before taking a logarithm at p = 1 and k = 0.
        rows = @. r * log(probs) + y * log1p(ifelse(iszero(y), zero(probs), -probs))
        return sum(rows .+ average)
    end
    shape = dense ? zero(r) : WD.loggamma(r)
    indices = CartesianIndices(y)
    return sum(eachindex(y)) do j
        i = indices[j]
        k = Float64(y[i])
        p = probabilities[i]
        term = r * log(p)
        if !iszero(k)
            coefficient = dense ? zero(r) : WD.loggamma(k + r) - shape - stats.offset[i]
            term += coefficient + k * log1p(-p)
        end
        term + average
    end
end

# Both logit and probability forms use the same success and failure totals.
# Keep the original coefficients, even when several rows share a parameter.
function count_summary(D, y, input, aggressive)
    D === WD.Poisson && return poisson_exposure(y, input; aggressive)
    D === WD.PoissonLog && return poisson_offsets(y, input; aggressive)
    return trial_observations(D, y, input; aggressive)
end

function count_groups(::Type{D}, y, input, selector, drop) where {D}
    return group_statistics(selector) do rows
        extra = input isa Vector ? view(input, rows) : input
        count_summary(D, view(y, rows), extra, drop)
    end
end

function count_rows(scope, D, args, idx, y, assigned)
    n = length(y)
    expr = assigned === nothing ? last(args) : assigned
    row = assigned === nothing ? idx : nothing
    poisson = D in (WD.Poisson, WD.PoissonLog)
    if poisson
        pair = row_factor(scope, expr, row, n, D === WD.Poisson ? (*) : (+))
        pair === nothing && return nothing
        expr, input = pair
        law = D
    else
        input = if D === WD.NegativeBinomial
            data_argument(scope, args[2], idx, n)
        elseif assigned === nothing && expr isa Symbol
            indexed_vector(scope, args[2], idx, n)
        else
            trial_counts(scope, args[2], idx, n)
        end
        input === nothing && return nothing
        law = D === WD.BinomialLogit ? WD.BernoulliLogit : WD.Bernoulli
    end
    drop = scope.drop_constants
    if expr isa Symbol &&
       expr !== row &&
       (poisson || assigned === nothing) &&
       parameter_shape(scope, expr) == ()
        s = count_summary(D, y, input, drop)
        s === nothing && return nothing
        value = :($score($law($expr), $(QuoteNode(s))))
        return (; value, guard=poisson || drop || :($wide_slope($expr)))
    end
    if D === WD.NegativeBinomial && assigned === nothing && indexed(expr, idx) isa Symbol
        # One probability per row. Keep numeric columns for the array backend.
        p = indexed(expr, idx)
        parameter_shape(scope, p) == size(y) || return nothing
        all(valid_count, y) && all(positive_scale, input) || return nothing
        yes, no = Float64.(input), Float64.(y)
        coefficient = drop ? 0.0 : failure_coefficient.(no, yes)
        all(isfinite, coefficient) || return nothing
        stats = (; z=zero(eltype(y)), yes, no, coefficient)
        groups = (; labels=eachindex(y), stats)
    else
        grouped = grouped_parameter(scope, expr, row, n)
        grouped === nothing && return nothing
        p, selector = grouped
        groups = count_groups(D, y, input, selector, drop)
        groups === nothing && return nothing
    end
    value = :($group_score($law, $p, $(QuoteNode(groups))))
    return (; value, guard=poisson || drop || :($wide_slope($p)))
end

function fixed_rows(scope, D, rhs, idx, y, assigned)
    args = rhs.args
    if (D in (WD.Poisson, WD.PoissonLog) && length(args) == 2) ||
       (D in (WD.Binomial, WD.BinomialLogit) && length(args) == 3) ||
       (
           D === WD.NegativeBinomial &&
           length(args) == 3 &&
           WrenCore.occurs_in_expr(args[3], idx)
       )
        return count_rows(scope, D, args, idx, y, assigned)
    elseif D in (WD.Gamma, WD.InverseGamma, WD.Exponential, WD.Weibull) &&
           assigned === nothing &&
           WrenCore.occurs_in_expr(last(args), idx)
        return scaled_rows(scope, D, args, idx, y)
    elseif D in (WD.Gamma, WD.InverseGamma, WD.NegativeBinomial) &&
           length(args) == 3 &&
           assigned === nothing
        θ = args[3]
        WrenCore.occurs_in_expr(θ, idx) && return nothing
        a = indexed_vector(scope, args[2], idx, length(y))
        a === nothing && return nothing
        # A precision fallback must never switch a fixed term on and off
        # with the value of the parameter.
        omit =
            scope.drop_constants &&
            (D === WD.NegativeBinomial || eltype(a) === Float64 || eltype(y) === Float64)
        s = varying_shapes(D, y, a; aggressive=omit)
        s === nothing || return (;
            value=:($shape_score($D, $θ, $(QuoteNode(s)))),
            guard=omit || :($wide_slope($θ)),
        )
    end
    return nothing
end

# Merge scalar sites only when the probability denotes one immutable binding.
# Retain the individual coefficients and the value returned by each observation.
function merge_trials!(scope, output)
    groups = Dict{Tuple{Symbol,Bool,Int},Vector{Int}}()
    block = 0
    for (i, stmt) in pairs(output)
        stmt isa LineNumberNode && continue
        if !(stmt isa Observe && stmt.lhs isa Symbol && simple_argument(stmt.rhs))
            block += 1
            continue
        end
        D = distribution(scope, stmt.rhs)
        D in (WD.Bernoulli, WD.BernoulliLogit, WD.Binomial, WD.BinomialLogit) || continue
        args = stmt.rhs.args
        length(args) == (D <: Union{WD.Bernoulli,WD.BernoulliLogit} ? 2 : 3) || continue
        p = last(args)
        p isa Symbol && parameter_shape(scope, p) == () || continue
        key = (p, D in (WD.BernoulliLogit, WD.BinomialLogit), block)
        push!(get!(Vector{Int}, groups, key), i)
    end
    for ((p, logit, _), indices) in groups
        length(indices) > 1 || continue
        y = map(i -> fixed(scope, output[i].lhs), indices)
        all(k -> k isa Integer, y) || continue
        trials = map(indices) do i
            args = output[i].rhs.args
            length(args) == 2 ? 1 : fixed(scope, args[2])
        end
        s = varying_trials(y, trials; aggressive=scope.drop_constants)
        s === nothing && continue
        coin = logit ? WD.BernoulliLogit : WD.Bernoulli
        value = :($score($coin($p), $(QuoteNode(s))))
        for i in indices
            site = output[i]
            reduced =
                i == first(indices) ?
                WrenExpr(:block, Any[AddLogLikelihood(site.name, value), site.lhs]) :
                OtherStatement(site.lhs)
            output[i] =
                Rewrite(site, reduced, scope, scope.drop_constants || :($wide_slope($p)))
        end
    end
end
