const STUDENT_LAWS = (WD.TDist, WD.Cauchy, WD.HalfCauchy)
const SHAPE_SCALE_LAWS = (WD.Gamma, WD.InverseGamma)
const LOG_SCALE_LAWS = (
    STUDENT_LAWS...,
    SHAPE_SCALE_LAWS...,
    WD.Exponential,
    WD.Normal,
    WD.HalfNormal,
    WD.LogNormal,
    WD.Laplace,
    WD.Logistic,
)

# Accept exp(h[i]) or a single-use σ = exp.(h). A cumulative log scale
# needs just the previous value, even when each increment has a common scale.
function log_scale_input(scope, prior, scale, idx)
    if isexpr(scale, :call, 2) && binding(scope, first(scale.args)) === exp
        x = indexed(last(scale.args), idx)
        x isa Symbol && x !== idx || return nothing
        return (; x, step=nothing, consumes_scale=false)
    end
    isexpr(prior, :(=), 2) || return nothing
    name, expr = prior.args
    indexed(scale, idx) === name && scope.writes[name] == 1 && scope.uses[name] == 2 ||
        return nothing
    unary_broadcast(expr) && binding(scope, first(expr.args)) === exp || return nothing
    x = only(last(expr.args).args)
    step = nothing
    if isexpr(x, :call, 2) && binding(scope, first(x.args)) === cumsum
        x = last(x.args)
        step = 1
        if isexpr(x, :call, 3) && first(x.args) === :.*
            _, a, b = x.args
            step, x = parameter_shape(scope, a) == () ? (a, b) : (b, a)
            parameter_shape(scope, step) == () || return nothing
        end
    end
    x isa Symbol || return nothing
    return (; x, step, consumes_scale=true)
end

function log_scale_plan(scope, D, prior, rhs, idx, y, batch)
    y isa Vector{Float64} || return nothing
    args = rhs.args
    arity = D === WD.TDist ? 3 : D === WD.Exponential ? 1 : 2
    length(args) == arity + 1 || return nothing
    input = log_scale_input(scope, prior, last(args), idx)
    input === nothing && return nothing
    (; x, step, consumes_scale) = input
    shape = D === WD.TDist || D in SHAPE_SCALE_LAWS ? args[2] : 1.0
    shape !== idx && parameter_shape(scope, shape) == () || return nothing
    # Keep Wren's specialized batches. A scalar loop, inline exp(h[i]) or
    # generic batch fallback would index a traced array one element at a time.
    batched =
        batch &&
        consumes_scale &&
        D in (WD.Normal, WD.LogNormal, WD.TDist, WD.Exponential, SHAPE_SCALE_LAWS...)
    guard = :($safe_logscales($shape, $x, $step, $(QuoteNode(length(y))), $batched))
    if D in SHAPE_SCALE_LAWS
        all(t -> isfinite(t) && t > 0, y) || return nothing
        value = :($gamma_scale_score($D, $shape, $x, $step, $(QuoteNode(log.(y)))))
    else
        value = location_scale_value(scope, D, args, idx, y, shape, x, step)
        value === nothing && return nothing
    end
    if !batched
        params = args[2:(end-1)]
        device = :($broadcast_density($D, $x, $step, $(QuoteNode(y)), $(params...)))
        value = :($(WD.within_compile)() ? $device : $value)
    end
    return (; value, guard, consumes_scale)
end

function broadcast_density(D, x, step, y, params...)
    h = step === nothing ? x : cumsum(step .* x)
    row(t, z) = logdensityof(D(params..., exp(t)), z)
    return sum(row.(h, y))
end

function location_scale_value(scope, D, args, idx, y, shape, x, step)
    μ = D === WD.Exponential ? 0.0 : args[end-1]
    center = fixed(scope, μ)
    center isa Real && μ !== idx || return nothing
    if D in (WD.HalfNormal, WD.HalfCauchy, WD.Exponential)
        iszero(center) && all(>=(0), y) || return nothing
    end
    D === WD.LogNormal && !all(>(0), y) && return nothing
    data = D === WD.LogNormal ? log.(y) : y
    residuals = iszero(center) ? data : data .- center
    all(r -> abs(r) <= sqrt(sqrt(floatmax(Float64))), residuals) || return nothing
    if D in STUDENT_LAWS
        logs = map(r -> 2 * log(abs(r)), residuals)
        value = :($student_score($D, $shape, $x, $step, $(QuoteNode(logs))))
    else
        unit = D === WD.LogNormal ? WD.Normal() : D()
        correction = D === WD.LogNormal ? -sum(data) : 0.0
        value = :($(+)(
            $scale_score($unit, $x, $step, $(QuoteNode(residuals))),
            $(QuoteNode(correction)),
        ))
    end
    return value
end

# Keep Wren's specialized batches on array backends and the original loop
# for other native precisions.
# Bound both residuals and exp(±h) so even a squared standardized residual
# stays in range. A log-domain calculation can hide overflow in the original.
function safe_logscales(shape, x, step, n, batched)
    x isa AbstractVector && length(x) == n || return false
    WD.within_compile() && return !batched
    shape isa Union{Float64,Int} &&
    isfinite(shape) &&
    shape > 0 &&
    x isa StridedVector{Float64} &&
    step isa Union{Float64,Int,Nothing} || return false
    h = 0.0
    for v in x
        h = step === nothing ? v : h + step * v
        abs(h) <= log(floatmax(Float64)) / 4 || return false
    end
    return true
end

# With scale exp(h), log(1 + ((y - μ) / exp(h))² / ν) is a softplus.
# A zero residual contributes exactly zero through log(0) = -Inf.
function student_score(D, ν, x, step, logs)
    n = length(logs)
    unit = D === WD.TDist ? WD.TDist(ν) : D()
    norm = n * logdensityof(unit, 0.0)
    half = (ν + 1.0) / 2
    shift = log(ν)
    terms, (_, scales) = sum_softplus(n, (0.0, 0.0)) do i, state
        previous, total = state
        h = step === nothing ? x[i] : previous + step * x[i]
        return logs[i] - shift - 2 * h, (h, total + h)
    end
    return norm - scales - half * terms
end

# A location-scale family needs only its unit density and the log Jacobian.
function scale_score(unit, x, step, residuals)
    h = score = 0.0
    for i in eachindex(residuals)
        h = step === nothing ? x[i] : h + step * x[i]
        score += logdensityof(unit, residuals[i] / exp(h)) - h
    end
    return score
end

# The logistic density is symmetric. Its correction is another softplus.
function scale_score(::WD.Logistic, x, step, residuals)
    terms, (_, score) = sum_softplus(length(residuals), (0.0, 0.0)) do i, state
        previous, total = state
        h = step === nothing ? x[i] : previous + step * x[i]
        u = -abs(residuals[i]) / exp(h)
        return u, (h, total + (u - h))
    end
    return score - 2 * terms
end

# The two laws use reciprocal standardized observations. Combine the log
# ratio and exponential per row before summing, especially for large shapes.
function gamma_scale_score(D, α, x, step, logs)
    h = score = 0.0
    norm = WD.loggamma(float(α))
    for i in eachindex(logs)
        h = step === nothing ? x[i] : h + step * x[i]
        ratio = D === WD.InverseGamma ? h - logs[i] : logs[i] - h
        score += (α * ratio - exp(ratio) - norm) - logs[i]
    end
    return score
end
