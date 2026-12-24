module WrenOptDelaysExt

import ComposableRecurrences as CR
using CensoredDistributions: primary_censored
using Distributions: Gamma, LogNormal, Weibull, Exponential, Uniform, cdf, params
using WrenOpt: WrenOpt, WrenExpr, isexpr, positional_call

function WrenOpt.native_operation(::typeof(CR.delay_masses), scope, expr)
    positional_call(expr, 2) || return expr
    isexpr(expr.args[2], :tuple) && return expr
    return WrenExpr(:call, Any[unit_masses, expr.args...])
end

# Double interval censoring first adds a uniform offset, then bins the
# result. Adjacent bins share a boundary. Keep the original censoring law
# and compute its CDF once per boundary, starting at zero on this support.
const Delay = Union{Gamma{Float64},LogNormal{Float64},Weibull{Float64},Exponential{Float64}}
unit_masses(f, d, n) = f(d, n)
function unit_masses(f::typeof(CR.delay_masses), d::Delay, n::Int)
    n > 1 || return f(d, n)
    # For very narrow relative windows the censoring law can use quadrature.
    d isa LogNormal && n > 1_000_000 && return primary_masses(d, n)
    boundary = WrenOpt.delay_moments(d)
    boundary === nothing && return primary_masses(d, n)

    # Integrate the CDF over [t-1,t] for the uniform offset. The next
    # window reuses both the CDF and the partial first moment at t.
    out = Vector{Float64}(undef, n)
    prev_cdf = prev_moment = prev_window = 0.0
    for i in eachindex(out)
        t = Float64(i)
        p, moment = boundary(t)
        window = t*p - (t-1)*prev_cdf - (moment - prev_moment)
        # Rounding can put a tail just outside [0,1]. Preserve the
        # censoring law's handling of zero mass before taking differences.
        d isa LogNormal && !(0 <= window <= 1) && return primary_masses(d, n)
        window = clamp(window, 0.0, 1.0)
        out[i] = max(window - prev_window, 0.0)
        prev_cdf, prev_moment, prev_window = p, moment, window
    end
    return out
end

function primary_masses(d, n)
    primary = primary_censored(d, Uniform(0.0, 1.0))
    out = Vector{Float64}(undef, n)
    previous = 0.0
    for i in eachindex(out)
        p = cdf(primary, Float64(i))
        out[i] = max(p - previous, 0.0)
        previous = p
    end
    return out
end

# The partial first moment of a LogNormal at t equals its mean times
# the CDF of a LogNormal with the log location shifted by σ².
function WrenOpt.delay_moments(d::LogNormal{Float64})
    μ, σ = params(d)
    # The shifted CDF can underflow even if the mean itself is finite.
    logmean = μ + σ^2 / 2
    logmean <= log(floatmax(Float64)) / 2 || return nothing
    m = exp(logmean)
    shifted = LogNormal(μ + σ^2, σ)
    return t -> (cdf(d, t), m * cdf(shifted, t))
end

end
