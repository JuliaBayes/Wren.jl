# Use a nearby origin to retain sub-ulp offsets. Normalize the weights before
# squaring them, so even a very precise observation has weight at most one.
function weighted_normal(y, σ)
    length(y) == length(σ) && !isempty(y) || return nothing
    all(isfinite, y) && all(x -> isfinite(x) && x > 0, σ) || return nothing
    scale, i = findmin(σ)
    origin = Float64(y[i])
    weight = sum(s -> abs2(scale / s), σ)
    offset = sum(j -> abs2(scale / σ[j]) * (y[j] - origin), eachindex(y)) / weight
    ss = sum(j -> abs2(((y[j] - origin) - offset) / σ[j]), eachindex(y))
    width = scale / sqrt(weight)
    norm = -sum(log, σ) - length(y) * WD.log2π / 2
    peak = norm - ss / 2
    isfinite(peak) && width > 0 || return nothing
    return (; origin, offset, width, peak, norm, residual=sqrt(ss), n=length(y))
end

@inline function normal_kernel(μ, s, scale)
    z = ((μ - s.origin) - s.offset) / s.width
    return s.norm - s.n * log(scale) - (abs2(z / scale) + abs2(s.residual / scale)) / 2
end

function exposures(scope, expr, idx, n)
    isexpr(expr, :call, 3) || return nothing
    f, a, b = expr.args
    (idx === nothing ? f === :.* : binding(scope, f) === (*)) || return nothing
    parameter_shape(scope, b) == () && ((a, b) = (b, a))
    a isa Symbol && a !== idx && parameter_shape(scope, a) == () || return nothing
    e = idx === nothing ? fixed(scope, b) : indexed_vector(scope, b, idx, n)
    e isa Vector{Float64} && length(e) == n || return nothing
    return a, e
end

function poisson_exposure(y, e)
    all(k -> isinteger(k) && k >= 0, y) || return nothing
    all(t -> isfinite(t) && t >= 0, e) || return nothing
    total, exposure = sum(Float64, y), sum(e)
    isfinite(exposure) && exposure > 0 || return nothing
    # Retain every original factorial and exposure term at the empirical rate.
    center = iszero(total) ? 1.0 : total / exposure
    peak = sum(i -> logdensityof(WD.Poisson(center * e[i]), y[i]), eachindex(y))
    isfinite(peak) && isfinite(center) && center > 0 || return nothing
    return (; total, exposure, center, peak)
end

@inline function poisson_kernel(λ, s)
    iszero(s.total) && return -s.exposure * λ
    rate = λ * one(s.exposure)
    return s.peak + s.total * (log(rate) - log(s.center)) - s.exposure * (rate - s.center)
end

function varying_trials(y, trials, reversed=nothing)
    trials isa Integer ||
        (trials isa AbstractVector{<:Integer} && length(trials) == length(y)) ||
        return nothing
    yes = no = coefficient = 0.0
    for i in eachindex(y)
        t = group_value(trials, i)
        isinteger(y[i]) && 0 <= y[i] <= t || return nothing
        n, k = Float64(t), Float64(y[i])
        t > 1 && (coefficient += WD.logbinom(n, k))
        flip = reversed !== nothing && reversed[i]
        yes += flip ? n - k : k
        no += flip ? k : n - k
    end
    return (; z=zero(eltype(y)), yes, no, coefficient)
end

# The shapes can vary even when the natural parameter of interest is shared.
# Keep the row normalizers: the sum of log Γ(aᵢ) is not log Γ(sum(aᵢ)).
function varying_shapes(D, y, a)
    all(x -> isfinite(x) && x > 0, a) || return nothing
    shape = sum(Float64, a)
    isfinite(shape) || return nothing
    if D === WD.NegativeBinomial
        all(x -> isinteger(x) && x >= 0, y) || return nothing
        coefficient = sum(eachindex(y)) do i
            k, r = Float64(y[i]), Float64(a[i])
            iszero(k) ? 0.0 : -log(k+r) - WD._logbeta(r, k+1)
        end
        no = sum(Float64, y)
        isfinite(no) && isfinite(coefficient) || return nothing
        return (; z=zero(eltype(y)), yes=shape, no, coefficient)
    end
    all(eachindex(y)) do i
        isfinite(y[i]) && (y[i] > 0 || (D === WD.Gamma && iszero(y[i]) && isone(a[i])))
    end || return nothing
    rate = D === WD.Gamma ? sum(Float64, y) : sum(x -> inv(Float64(x)), y)
    constant = sum(eachindex(y)) do i
        iszero(y[i]) && return 0.0
        α = Float64(a[i])
        power = D === WD.Gamma ? α-1 : -α-1
        power * log(Float64(y[i])) - WD.loggamma(α)
    end
    isfinite(rate) && isfinite(constant) || return nothing
    return (; shape, rate, constant)
end

shape_score(::Type{WD.Gamma}, θ, s) = s.constant - s.shape * log(θ) - s.rate / θ
shape_score(::Type{WD.InverseGamma}, θ, s) = s.constant + s.shape * log(θ) - s.rate * θ
shape_score(::Type{WD.NegativeBinomial}, p, s) = score(WD.Bernoulli(p), s)

# Write a row scale as θ * e[i] or θ / e[i]. Inverting a rate reverses
# the direction of the adjustment, including the sign of its log Jacobian.
function row_scales(scope, expr, idx, n)
    scale = indexed_vector(scope, expr, idx, n)
    rate = false
    if scale isa Vector{Float64}
        θ, e, divide = 1.0, scale, false
    elseif isexpr(expr, :call, 3) &&
           binding(scope, first(expr.args)) === (/) &&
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
    all(t -> isfinite(t) && t > 0, e) || return nothing
    return (; θ, e, divide, rate)
end

# The original scale combines the parameter with a Float64 exposure.
common_scale(s) = s.rate ? :($(/)(1.0, $(s.θ))) : :($(*)($(s.θ), 1.0))

function rescale(y, scales)
    (; e, divide) = scales
    data = divide ? y .* e : y ./ e
    all(i -> iszero(y[i]) || !iszero(data[i]), eachindex(y)) || return nothing
    jac = sum(log, e)
    return data, divide ? -jac : jac
end

function scaled_rows(scope, D, args, idx, y)
    length(args) == (D === WD.Exponential ? 2 : 3) || return nothing
    scales = row_scales(scope, last(args), idx, length(y))
    scales === nothing && return nothing
    shape = args[2:(end-1)]
    any(a -> WrenCore.occurs_in_expr(a, idx), shape) && return nothing
    transformed = rescale(y, scales)
    transformed === nothing && return nothing
    data, jac = transformed
    s = summarize(D, data, fixed(scope, args[2]))
    s isa NamedTuple || return nothing
    value = :($(-)($score($D($(shape...), $(common_scale(scales))), $(QuoteNode(s))), $jac))
    return (; value, guard=true)
end

function fixed_rows(scope, D, rhs, idx, y, assigned)
    args = rhs.args
    if D === WD.Poisson && length(args) == 2
        pair =
            assigned === nothing ? exposures(scope, args[2], idx, length(y)) :
            exposures(scope, assigned, nothing, length(y))
        pair === nothing && return nothing
        λ, e = pair
        s = poisson_exposure(y, e)
        s === nothing ||
            return (; value=:($poisson_kernel($λ, $(QuoteNode(s)))), guard=true)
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
        s = varying_shapes(D, y, a)
        s === nothing || return (;
            value=:($shape_score($D, $θ, $(QuoteNode(s)))),
            guard=:($wide_slope($θ)),
        )
    elseif D in (WD.Binomial, WD.BinomialLogit) && length(args) == 3
        p = assigned === nothing ? args[3] : assigned
        coin = D === WD.Binomial ? WD.Bernoulli : WD.BernoulliLogit
        if assigned === nothing &&
           p isa Symbol &&
           p !== idx &&
           parameter_shape(scope, p) == ()
            s = varying_trials(y, indexed_vector(scope, args[2], idx, length(y)))
            s === nothing && return nothing
            value = :($score($coin($p), $(QuoteNode(s))))
        else
            isexpr(p, :ref, 2) || return nothing
            p, key = p.args
            p isa Symbol && parameter_shape(scope, p) isa Tuple{Int} || return nothing
            selector = fixed(scope, assigned === nothing ? indexed(key, idx) : key)
            selector isa Vector{<:Base.BitInteger} && length(selector) == length(y) ||
                return nothing
            trials = trial_counts(scope, args[2], idx, length(y))
            trials === nothing && return nothing
            groups = group_statistics(D, y, selector, trials)
            groups === nothing && return nothing
            value = :($group_score($coin, $p, $(QuoteNode(groups))))
        end
        return (; value, guard=:($wide_slope($p)))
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
        s = varying_trials(y, trials)
        s === nothing && continue
        coin = logit ? WD.BernoulliLogit : WD.Bernoulli
        value = :($score($coin($p), $(QuoteNode(s))))
        for i in indices
            site = output[i]
            reduced =
                i == first(indices) ?
                WrenExpr(:block, Any[AddLogLikelihood(site.name, value), site.lhs]) :
                OtherStatement(site.lhs)
            output[i] = Rewrite(site, reduced, scope.conditioned, :($wide_slope($p)))
        end
    end
end
